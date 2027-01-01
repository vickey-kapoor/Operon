"""PR gate (KAN-216, KAN-227): classification, merge readiness and the workflow's safety rails. Fully offline."""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from functools import cache, partial
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pytest
import yaml

from tests.ci.conftest import load_script

ROOT = Path(__file__).resolve().parents[2]
gate = load_script("pr_gate")

CF = gate.ChangedFile
HEAD = "a" * 40
OLD = "b" * 40


def _workflow_files(root: Path = ROOT) -> list[Path]:
    folder = root / ".github" / "workflows"
    return sorted(folder.glob("*.yml")) + sorted(folder.glob("*.yaml"))


# Workflows that run only offline checks; every other workflow is scanned by the import guard below.
OFFLINE_WORKFLOWS = ("ci.yml", "red-test.yml", "security.yml")
REAL_WF = {p.name: p.read_text(encoding="utf-8") for p in _workflow_files()}
# Offline means no key: these workflows read no secret and no environment.
assert not any("secrets." in REAL_WF[n] or "environment:" in REAL_WF[n] for n in OFFLINE_WORKFLOWS)


@pytest.mark.parametrize(
    ("files", "fork", "expected"),
    [
        ([CF("docs/architecture.md")], False, "low-risk"),
        ([CF("tests/agent/test_x.py", "added"), CF("README.md"), CF("docs/a/b.png")], False, "low-risk"),
        ([CF("dashboard/app.js"), CF("dashboard/README.md"), CF("dashboard/index.html")], False, "low-risk"),
        ([CF("dashboard/style.css"), CF("dashboard/static/x.css")], False, "low-risk"),
        ([CF("tests/executor/test_a.py"), CF("tests/x_test.py"), CF("tests/agent/__init__.py")], False, "low-risk"),
        ([CF("tests/fixtures/site/page.html"), CF("tests/fixtures/data.json")], False, "low-risk"),
        ([CF("tests/pytest.ini")], False, "risky"),
        ([CF("tests/setup.cfg")], False, "risky"),
        ([CF("tests/tox.ini")], False, "risky"),
        ([CF("tests/pyproject.toml")], False, "risky"),
        ([CF("tests/x.py")], False, "risky"),
        ([CF("tests/browser_e2e/harness.py")], False, "risky"),
        ([CF("tests/fixtures/plugin.py")], False, "risky"),
        ([CF("tests/fixtures/pytest.ini")], False, "risky"),
        ([CF("docs/tox.ini")], False, "risky"),
        ([CF("dashboard/api/blob.js")], False, "risky"),
        ([CF("dashboard/server/db.js")], False, "risky"),
        ([CF("dashboard/scripts/blob-upload.mjs")], False, "risky"),
        ([CF("dashboard/dev-server.js")], False, "risky"),
        ([CF("dashboard/api/page.html")], False, "risky"),
        ([CF("tests/agent/test_new.py", "renamed", "tests/agent/test_old.py")], False, "low-risk"),
        ([CF("tests/agent/helper.py", "renamed", "tests/agent/test_old.py")], False, "risky"),
        ([CF("docs/old_test.md", "renamed", "tests/agent/x_test.py")], False, "risky"),
        ([CF("src/operon/agent/actions/translation.py")], False, "risky"),
        ([CF("src/operon/models/policy.py")], False, "risky"),
        ([CF("src/operon/agent/app_catalog.py")], False, "risky"),
        ([CF("src/operon/agent/actions/zoom.py")], False, "risky"),
        ([CF("src/operon/agent/hitl.py")], False, "risky"),
        ([CF("AGENTS.override.md")], False, "risky"),
        ([CF("CLAUDE.local.md")], False, "risky"),
        ([CF("tests/AGENTS.override.md")], False, "risky"),
        ([CF("docs/agents.override.md")], False, "risky"),
        ([CF("docs/GEMINI.md")], False, "risky"),
        ([CF("docs/copilot-instructions.md")], False, "risky"),
        ([CF(".cursorrules")], False, "risky"),
        ([CF(".windsurfrules")], False, "risky"),
        ([CF("docs/claude-notes.md")], False, "low-risk"),
        ([CF("src/operon/core/paths.py")], False, "risky"),
        ([CF("src/operon/api/observer.py")], False, "risky"),  # KAN-319: the cost code moved to run_usage.py
        ([CF("src/operon/api/run_outcome.py")], False, "risky"),  # KAN-319: split out of observer.py, stays risky
        ([CF("src/operon/api/run_usage.py")], False, "needs-vickey"),
        ([CF("src/operon/api/run_usage/__init__.py", "added")], False, "needs-vickey"),  # package shadows run_usage.py
        ([CF("evals/replay.py")], False, "risky"),
        ([CF("evals/failure_cause.py")], False, "risky"),
        ([CF("evals/replay.py", "added")], False, "needs-vickey"),
        ([CF("evals/failure_cause.py", "removed")], False, "needs-vickey"),
        ([CF("evals/live_smoke.py")], False, "risky"),
        ([CF("evals/CLAUDE.md")], False, "risky"),
        ([CF("infra/gcp/README.md")], False, "risky"),
        ([CF("scripts/bench-runners/notes.md")], False, "risky"),
        ([CF("scripts/bench-runners/NOTES.MD", "added")], False, "risky"),
        ([CF("evals/old.md", "removed")], False, "risky"),
        ([CF("evals/y.md", "renamed", "evals/x.md")], False, "risky"),
        ([CF("evals/x.py", "renamed", "evals/x.md")], False, "needs-vickey"),
        ([CF("evals/x.md")], False, "risky"),
        ([CF(".github/workflows/ci.yml")], False, "risky"),
        ([CF(".github/workflows/ci.yml", "added")], False, "needs-vickey"),
        ([CF(".github/workflows/ci.yml", "removed")], False, "needs-vickey"),
        ([CF(".github/workflows/ci2.yml", "renamed", ".github/workflows/ci.yml")], False, "needs-vickey"),
        ([CF(".github/workflows/ci.yml", "renamed", ".github/workflows/ci2.yml")], False, "needs-vickey"),
        ([CF(".github/workflows/CI.yml")], False, "needs-vickey"),
        ([CF(".github/workflows/benchmark.yml")], False, "needs-vickey"),
        ([CF(".github/workflows/pr-gate.yml")], False, "needs-vickey"),
        ([CF(".github/workflows/gate-dryrun-called.yml")], False, "needs-vickey"),
        ([CF(".github/actions/x/action.yml")], False, "needs-vickey"),
        ([CF("scripts/.claude/commands/x.md")], False, "needs-vickey"),
        ([CF("evals/.claude/agents/x.md")], False, "needs-vickey"),
        ([CF("infra/.claude/skills/a/SKILL.md")], False, "needs-vickey"),
        ([CF("scripts/.claude/settings.md")], False, "needs-vickey"),
        ([CF("evals/.dot/workflows/x.md")], False, "needs-vickey"),
        ([CF("evals/.github/workflows/x.md")], False, "needs-vickey"),
        ([CF("evals/y.md", "renamed", "evals/.claude/x.md")], False, "needs-vickey"),
        ([CF("evals/x.md", "renamed", "evals/x.py")], False, "needs-vickey"),
        ([CF("evals/x.md", "renamed", "evals/live_bench.py")], False, "needs-vickey"),
        ([CF("src/operon/api/dependencies.py")], False, "risky"),
        ([CF("src/operon/store/checkpoints.py")], False, "risky"),
        ([CF("docs/a.md", "renamed", "src/operon/core/paths.py")], False, "risky"),
        ([CF("docs/a.md", "renamed", "src/operon/agent/actions/zoom.py")], False, "risky"),
        ([CF("src/operon/agent/actions/__init__.py")], False, "risky"),
        ([CF("src/operon/store/__init__.py")], False, "risky"),
        ([CF("src/operon/core/urls/__init__.py", "added")], False, "risky"),
        ([CF("src/operon/agent/loop/__init__.py", "added")], False, "risky"),
        ([CF("src/operon/core/urls/__init__.py")], False, "risky"),  # even "modified": package shadows urls.py
        ([CF("src/json.py", "added")], False, "risky"),
        ([CF("src/httpx/__init__.py", "added")], False, "risky"),
        ([CF("src/operon/agent/actions/selector.py", "modified")], False, "low-risk"),
        ([CF("src/operon/agent/actions/new_thing.py", "added")], False, "risky"),
        ([CF("src/operon/agent/actions/new_thing.py", "renamed", "src/operon/agent/actions/zoom.py")], False, "risky"),
        ([CF("src/operon/agent/actions/new_thing.py", "copied")], False, "risky"),
        ([CF("src/other/mod.py")], False, "risky"),
        ([CF("src/operon/agent/perception/service.py")], False, "risky"),
        ([CF("docs/notes.txt")], False, "risky"),
        ([CF("docs/run.sh")], False, "risky"),
        ([CF("docs/shot.PNG"), CF("docs/a.svg"), CF("docs/b.webp")], False, "low-risk"),
        ([CF("src/operon/agent/__pycache__/loop.cpython-314.pyc")], False, "risky"),
        ([CF("src/operon/agent/loop.so")], False, "risky"),
        ([CF("src/operon/x.pyd")], False, "risky"),
        ([CF("tests/fixtures/a.pyc")], False, "risky"),
        ([CF("docs/x.pth")], False, "risky"),
        ([CF("docs/__pycache__/a.md")], False, "risky"),
        ([CF("src/operon/data.json")], False, "risky"),
        ([CF("src/operon/agent/prompts.txt")], False, "low-risk"),
        ([CF("docs/CLAUDE-CODE-REFERENCE.md")], False, "risky"),
        ([CF("src/sitecustomize.py")], False, "risky"),
        ([CF("src/operon/sitecustomize.py")], False, "risky"),
        ([CF("src/operon/__init__.py")], False, "risky"),
        ([CF("src/operon/api/runtime/events.py")], False, "risky"),
        ([CF("src/operon/store/run_store.py")], False, "risky"),
        ([CF("tests/ci/test_y.py")], False, "risky"),
        ([CF("tests/executor/conftest.py")], False, "risky"),
        ([CF("tests/test_invariants.py")], False, "risky"),
        ([CF("dashboard/package.json")], False, "risky"),
        ([CF("dashboard/vercel.json")], False, "risky"),
        ([CF("dashboard/postcss.config.js")], False, "risky"),
        ([CF("evals/harness.py")], False, "risky"),  # a free offline module
        ([CF("evals/live_bench.py")], False, "needs-vickey"),
        ([CF("scripts/red_test_check.py")], False, "risky"),  # a free script
        ([CF("scripts/research_scan.py")], False, "needs-vickey"),
        ([CF("scripts/bench-runners/x.sh")], False, "needs-vickey"),
        ([CF("docker/Dockerfile")], False, "risky"),
        ([CF(".gitleaks.toml")], False, "risky"),
        ([CF(".bandit-baseline.json")], False, "risky"),
        ([CF("pyproject.toml")], False, "risky"),
        ([CF("uv.lock")], False, "risky"),
        ([CF("docs/.hidden.md")], False, "risky"),
        ([CF("SECURITY.md")], False, "risky"),
        ([CF("docs/CLAUDE.md")], False, "risky"),
        ([CF("CLAUDE.MD")], False, "risky"),
        ([CF(".GitHub/x.yml")], False, "risky"),
        ([CF("src/operon/Executor/desktop.py")], False, "risky"),
        ([CF("Tests/test_old.py", "removed")], False, "risky"),
        ([CF("some_new_top_level.txt")], False, "risky"),
        ([CF("src/operon/environments/live.py")], False, "risky"),
        ([CF("src/operon/api/routes/browser.py")], False, "risky"),
        ([CF("src/operon/clients/gemini.py")], False, "needs-vickey"),
        ([CF("src/operon/cli.py")], False, "risky"),
        ([CF("src/operon/agent/actions/selector.py")], False, "low-risk"),
        ([CF("docs/a.md"), CF("src/operon/executor/desktop.py")], False, "risky"),
        ([CF("src/operon/core/settings.py")], False, "needs-vickey"),
        ([CF("src/operon/agent/policy/trust_gate.py")], False, "risky"),
        ([CF("src/operon/core/urls.py")], False, "risky"),
        ([CF("CLAUDE.md")], False, "risky"),
        ([CF("evals/live_smoke.py")], False, "risky"),  # an old runner no paid workflow runs (KAN-319)
        ([CF("evals/live_bench.py")], False, "needs-vickey"),
        ([CF("tests/test_old.py", "removed")], False, "risky"),
        ([CF("docs/x.md", "renamed", "tests/test_old.py")], False, "risky"),
        ([CF("src/operon/agent/actions/zoom.py", "renamed", "src/operon/executor/x.py")], False, "risky"),
        ([CF("docs/architecture.md")], True, "risky"),
        ([CF("src/operon/agent/actions/selector.py")], True, "risky"),
        ([CF("scripts/x.py")], True, "needs-vickey"),
        ([CF("evals/recordings/x.json")], False, "risky"),  # not needs-vickey, but outside the low-risk kinds
        ([CF("evals/recordings/README.md")], False, "risky"),  # docs (KAN-319)
        ([CF("src/operon/api/runtime_config.py")], False, "needs-vickey"),
        ([CF("src/operon/agent/backends/model_adapter/models.yaml")], False, "needs-vickey"),
        ([CF("src/operon/api/runtime/services.py")], False, "needs-vickey"),
        ([CF("src/operon/clients/anthropic.py")], False, "needs-vickey"),
        ([CF("tests/ci/test_pr_gate.py")], False, "needs-vickey"),
        ([], False, "risky"),
        ([CF("docs/../.github/x.yml")], False, "risky"),
    ],
)
def test_classify(files: list[Any], fork: bool, expected: str) -> None:
    assert gate.classify(files, fork)[0] == expected


def test_a_pr_with_max_files_needs_vickey() -> None:
    """The files API may have cut the list short, so the files we cannot see could be needs-vickey ones."""
    files = [CF(f"docs/f{i}.md") for i in range(gate.MAX_FILES)]
    assert gate.classify(files, False)[0] == "needs-vickey"
    assert gate.classify(files[:-1], False)[0] == "low-risk"


@pytest.mark.parametrize(
    ("path", "paid"),
    [
        ("evals/recordings/x.json", False),
        ("evals/recordings/README.md", True),
        ("evals/recordings/sub/x.py", True),
        ("evals/recordings/x.json.py", True),
    ],
)
def test_recordings_exemption_is_json_only(path: str, paid: bool) -> None:
    assert gate.is_paid_run_path(path) is paid


def _pr(**over: Any) -> dict[str, Any]:
    pr: dict[str, Any] = {
        "number": 7,
        "state": "open",
        "draft": False,
        "labels": [{"name": "low-risk"}],
        "head": {"sha": HEAD, "repo": {"full_name": "o/r"}},
        "base": {"ref": "main", "repo": {"full_name": "o/r"}},
        "mergeable_state": "clean",
        "body": "Real check: https://github.com/o/r/actions/runs/1 showed X",
    }
    pr.update(over)
    return pr


def _codex(sha: str = HEAD, status: str = "completed", unresolved: bool = False) -> dict[str, Any]:
    state = {"commit_sha": sha, "status": status, "has_unresolved_findings": unresolved}
    return {
        "user": {"login": gate.CODEX_BOT},
        "author_association": "NONE",
        "body": "<!-- codex-review-state:v1 " + json.dumps({"code_review": state}) + " -->",
    }


def _backup_comment(
    sha: str = HEAD,
    unresolved: bool = False,
    run_id: int = 7,
    login: str = gate.BACKUP_BOT,
    status: str = "completed",
) -> dict[str, Any]:
    payload = {
        "commit_sha": sha,
        "status": status,
        "has_unresolved_findings": unresolved,
        "run_id": run_id,
    }
    return {"user": {"login": login}, "body": "<!-- " + gate.BACKUP_MARKER + " " + json.dumps(payload) + " -->"}


def _backup_run(
    sha: str = HEAD,
    unresolved: bool = False,
    run_id: int = 7,
    event: str = "workflow_run",
) -> dict[str, Any]:
    return {
        "id": run_id,
        "path": gate.BACKUP_WORKFLOW,
        "event": event,
        "head_branch": gate.BACKUP_BRANCH,
        "status": "completed",
        "conclusion": "success",
        "verdicts": [{"commit_sha": sha, "has_unresolved_findings": unresolved, "pr": 7, "base": "main"}],
    }


def _marker(sha: str = HEAD, assoc: str = "OWNER", kind: str = "User") -> dict[str, Any]:
    return {
        "user": {"login": "someone", "type": kind},
        "author_association": assoc,
        "body": f"<!-- operon-verifier: PASS {sha} -->",
    }


def _run(name: str, sha: str = HEAD, **over: Any) -> dict[str, Any]:
    """A check run from the verifier app by default."""
    run: dict[str, Any] = {
        "id": 100,
        "name": name,
        "head_sha": sha,
        "status": "completed",
        "conclusion": "success",
        "app": {"slug": gate.VERIFIER_APP_SLUG, "id": gate.VERIFIER_APP_ID},
    }
    run.update(over)
    return run


ACTIONS = {"slug": "github-actions"}
BASE_CHECKS = [
    {"name": n, "status": "completed", "conclusion": "success", "app": ACTIONS} for n in gate.REQUIRED_CHECKS
]
GOOD_CHECKS = [*BASE_CHECKS, _run(gate.VERIFIER_CHECK)]
TOP_CHECKS = [*GOOD_CHECKS, _run(gate.TOP_REVIEW_CHECK, id=101)]
GOOD_STATUS = {"state": "pending", "statuses": []}  # no statuses at all
GOOD_PROOF = {
    "runs": {
        "1": {
            "head_sha": HEAD,
            "conclusion": "success",
            "status": "completed",
            "jobs_complete": True,
            "jobs": [{"id": 10, "name": "Desktop (Linux container)", "conclusion": "success", "head_sha": HEAD}],
        }
    },
    "comments": {},
    "unreadable": {},
}


def _ready(**kw: Any) -> tuple[bool, list[str]]:
    extra: dict[str, Any] = {}
    for name in ("files", "backup_runs", "carry", "notes"):
        if name in kw:
            extra[name] = kw[name]
    risk = kw.get("risk", "low-risk")
    if "checks" in kw:
        checks = kw["checks"]
    else:
        checks = BASE_CHECKS
    return gate.merge_ready(
        kw.get("pr", _pr()),
        checks,
        kw.get("comments", [_codex()]),
        kw.get("ignore", ()),
        risk=risk,
        status=kw.get("status", GOOD_STATUS),
        proof=kw["proof"] if "proof" in kw else GOOD_PROOF,
        **extra,
    )


def test_all_good_is_ready() -> None:
    assert _ready() == (True, ["all gates passed"])


def test_a_clean_codex_review_of_the_head_is_accepted() -> None:
    assert _ready(comments=[_codex()], backup_runs=[]) == (True, ["all gates passed"])


@pytest.mark.parametrize("risk", ["low-risk", "risky"])
def test_a_clean_backup_review_of_the_head_is_accepted_for_an_ordinary_pr(risk: str) -> None:
    ok, why = _ready(
        pr=_pr(labels=[{"name": risk}]),
        risk=risk,
        comments=[_backup_comment()],
        backup_runs=[_backup_run()],
    )
    assert (ok, why) == (True, ["all gates passed"])


def test_a_backup_review_of_an_older_head_is_rejected() -> None:
    ok, why = _ready(comments=[_backup_comment(sha=OLD)], backup_runs=[_backup_run(sha=OLD)])
    assert not ok
    assert any("another commit" in w for w in why), why


@pytest.mark.parametrize(
    ("labels", "risk"),
    [(["needs-vickey"], "low-risk"), (["low-risk"], "needs-vickey")],
)
def test_a_backup_review_does_not_merge_a_needs_vickey_pr(labels: list[str], risk: str) -> None:
    ok, why = _ready(
        pr=_pr(labels=[{"name": name} for name in labels]),
        risk=risk,
        comments=[_backup_comment()],
        backup_runs=[_backup_run()],
    )
    assert not ok
    assert any("needs-vickey, not merged by the gate" in w for w in why), why


def test_a_lookalike_backup_comment_is_rejected() -> None:
    ok, why = _ready(comments=[_backup_comment(login="attacker")], backup_runs=[_backup_run()])
    assert not ok
    assert any("no Codex review summary" in w for w in why), why


def test_a_backup_review_with_findings_is_not_clean() -> None:
    ok, why = _ready(
        comments=[_backup_comment(unresolved=True)],
        backup_runs=[_backup_run(unresolved=True)],
    )
    assert not ok
    assert any("unresolved findings" in w for w in why), why


def test_an_earlier_clean_backup_stands_when_the_newest_marker_failed() -> None:
    older = _backup_comment(run_id=7)
    newer = _backup_comment(run_id=8)
    failed = _backup_run(run_id=8)
    failed["conclusion"] = "failure"
    ok, why = _ready(comments=[older, newer], backup_runs=[_backup_run(), failed])
    assert ok, why


def test_a_backup_reviewed_against_another_base_is_not_reused_on_main() -> None:
    """A clean artifact of the diff against a feature branch does not count after the pull request targets main."""
    run = _backup_run()
    run["verdicts"][0]["base"] = "feature"
    ok, why = _ready(comments=[_backup_comment()], backup_runs=[run])
    assert not ok
    assert any("against main" in w for w in why), why


def test_a_shared_head_uses_the_verdict_for_this_pull_request() -> None:
    run = _backup_run()
    run["verdicts"] = [
        {"commit_sha": HEAD, "has_unresolved_findings": True, "pr": 8, "base": "main"},
        {"commit_sha": HEAD, "has_unresolved_findings": False, "pr": 7, "base": "main"},
    ]
    ok, why = _ready(comments=[_backup_comment()], backup_runs=[run])
    assert ok, why


def test_an_in_progress_codex_review_does_not_block_a_clean_backup() -> None:
    ok, why = _ready(comments=[_codex(status="in_progress"), _backup_comment()], backup_runs=[_backup_run()])
    assert ok, why


def test_an_in_progress_rereview_does_not_erase_completed_findings() -> None:
    """A pending re-review of this head does not clear an earlier completed findings review."""
    ok, why = _ready(
        comments=[_codex(unresolved=True), _codex(status="in_progress"), _backup_comment()],
        backup_runs=[_backup_run()],
    )
    assert not ok
    assert any("unresolved" in w for w in why), why


def test_a_later_summary_for_an_older_head_does_not_hide_findings_on_this_head() -> None:
    """A completed findings review of this head still blocks, even when a later summary names an older commit."""
    ok, why = _ready(
        comments=[_codex(unresolved=True), _codex(sha=OLD), _backup_comment()],
        backup_runs=[_backup_run()],
    )
    assert not ok
    assert any("unresolved" in w for w in why), why


def test_codex_findings_are_not_cleared_by_a_clean_backup() -> None:
    ok, why = _ready(comments=[_codex(unresolved=True), _backup_comment()], backup_runs=[_backup_run()])
    assert not ok
    assert any("unresolved" in w for w in why), why


def test_codex_findings_in_the_other_hex_case_are_not_cleared_by_a_clean_backup() -> None:
    ok, why = _ready(
        comments=[_codex(sha=HEAD.upper(), unresolved=True), _backup_comment()],
        backup_runs=[_backup_run()],
    )
    assert not ok
    assert any("unresolved findings" in w for w in why), why


def test_a_backup_run_from_a_pull_request_event_is_rejected() -> None:
    ok, _why = _ready(comments=[_backup_comment()], backup_runs=[_backup_run(event="pull_request")])
    assert not ok


def test_a_backup_comment_that_disagrees_with_the_artifact_is_rejected() -> None:
    ok, why = _ready(comments=[_backup_comment(unresolved=False)], backup_runs=[_backup_run(unresolved=True)])
    assert not ok
    assert any("match" in w or "workflow run" in w for w in why), why


def test_backup_marker_constants() -> None:
    assert gate.BACKUP_MARKER == "operon-backup-review:v1"
    assert gate.BACKUP_BOT == "github-actions[bot]"


def test_skipped_and_neutral_checks_count_as_good() -> None:
    checks = GOOD_CHECKS + [
        {"name": "A", "status": "completed", "conclusion": "skipped"},
        {"name": "B", "status": "completed", "conclusion": "neutral"},
    ]
    assert _ready(checks=checks)[0]


@pytest.mark.parametrize(
    ("kw", "reason"),
    [
        ({"comments": [_codex(sha=OLD), _marker()]}, "another commit"),
        ({"comments": [_codex(unresolved=True), _marker()]}, "unresolved"),
        ({"comments": [_codex(status="in_progress"), _marker()]}, "status"),
        ({"comments": [_marker()]}, "no Codex"),
        ({"checks": GOOD_CHECKS + [{"name": "X", "status": "in_progress", "conclusion": None}]}, "still running"),
        ({"checks": GOOD_CHECKS + [{"name": "X", "status": "completed", "conclusion": "failure"}]}, "failure"),
        ({"checks": []}, "no check runs"),
        (
            {"checks": GOOD_CHECKS[1:]},
            "blocked by a required check that never ran on the head (its workflow did not start, failed to start, "
            "or was skipped): Test (Python 3.14)",
        ),
        ({"checks": [{**GOOD_CHECKS[0], "conclusion": "skipped"}, *GOOD_CHECKS[1:]]}, "required check not successful"),
        ({"checks": [{**GOOD_CHECKS[0], "conclusion": "failure"}, *GOOD_CHECKS[1:]]}, "required check not successful"),
        ({"status": {"state": "pending", "statuses": [{"state": "pending"}]}}, "combined status"),
        ({"status": {"state": "failure", "statuses": [{"state": "failure"}]}}, "combined status"),
        ({"status": None}, "combined status not read"),
        ({"pr": _pr(draft=True)}, "draft"),
        ({"pr": _pr(labels=[{"name": "risky"}])}, "does not match the label"),
        ({"pr": _pr(labels=[{"name": "low-risk"}, {"name": "risky"}])}, "labelled"),
        ({"risk": "risky"}, "fresh classification"),
        ({"checks": [{**GOOD_CHECKS[0], "app": {"slug": "evil"}}, *GOOD_CHECKS[1:]]}, "blocked by a required check that never ran on the head"),
        ({"checks": [{**GOOD_CHECKS[0], "app": None}, *GOOD_CHECKS[1:]]}, "blocked by a required check that never ran on the head"),
        ({"pr": _pr(base={"ref": "dev", "repo": {"full_name": "o/r"}})}, "does not target main"),
    ],
)
def test_not_ready(kw: dict[str, Any], reason: str) -> None:
    ok, why = _ready(**kw)
    assert not ok
    assert any(reason in w for w in why), why


def test_a_successful_status_is_ready() -> None:
    assert _ready(status={"state": "success", "statuses": [{"state": "success"}]})[0]


def test_the_gates_own_check_is_ignored() -> None:
    running = GOOD_CHECKS + [{"name": "Sweep and merge", "status": "in_progress", "conclusion": None}]
    assert not _ready(checks=running)[0]
    assert _ready(checks=running, ignore=["Sweep and merge"])[0]


# A real Codex summary comment: the braces of its state are HTML entities.
REAL_CODEX_BODY = (
    "<!-- codex-pull-request-review-summary -->\n"
    '<!-- codex-review-state:v1 &#123;"code_review":&#123;"commit_sha":"25a58541f3142fc74aba50e0e63f0905d4ec1bd5",'
    '"has_any_findings":false,"has_unresolved_findings":false,"status":"completed"&#125;,'
    '"security_review":&#123;"commit_sha":null,"has_any_findings":null,"has_unresolved_findings":null,'
    '"status":null&#125;&#125; -->\n\n'
    "<details>\n<summary><strong>Codex Review Summary</strong>: ✅ Completed</summary>"
)
REAL_SHA = "25a58541f3142fc74aba50e0e63f0905d4ec1bd5"


def _real_codex() -> dict[str, Any]:
    return {"user": {"login": gate.CODEX_BOT}, "author_association": "NONE", "body": REAL_CODEX_BODY}


def test_real_codex_comment_ready_when_sha_matches() -> None:
    pr = _pr(head={"sha": REAL_SHA, "repo": {"full_name": "o/r"}})
    proof = {"runs": {"1": _one_run(REAL_SHA)}, "comments": {}, "unreadable": {}}
    assert _ready(pr=pr, checks=BASE_CHECKS, comments=[_real_codex()], proof=proof) == (True, ["all gates passed"])


def test_real_codex_comment_stale_sha_is_not_ready() -> None:
    ok, why = _ready(comments=[_real_codex(), _marker()])
    assert not ok
    assert any("another commit" in w for w in why), why


def test_codex_state_from_another_author_is_ignored() -> None:
    fake = _codex()
    fake["user"] = {"login": "attacker"}
    assert not _ready(comments=[fake, _marker()])[0]


def _top(sha: str = HEAD, assoc: str = "OWNER", kind: str = "User", body: str = "") -> dict[str, Any]:
    return {
        "user": {"login": "someone", "type": kind},
        "author_association": assoc,
        "body": f"Top review verdict: PASS\n<!-- operon-top-review: PASS {sha} -->{body}",
    }


RISKY_PR = _pr(labels=[{"name": "risky"}])


def test_risky_with_every_other_proof_and_no_top_review_is_ready() -> None:
    assert _ready(pr=RISKY_PR, risk="risky", checks=BASE_CHECKS, comments=[_codex(), _marker()]) == (
        True,
        ["all gates passed"],
    )


@pytest.mark.parametrize("risk", ["low-risk", "risky"])
def test_codex_clean_and_no_verifier_marker_is_ready(risk: str) -> None:
    """A marker comment grants nothing. Green CI and a clean Codex review make an ordinary PR ready."""
    pr = _pr(labels=[{"name": risk}])
    assert _ready(pr=pr, risk=risk, checks=BASE_CHECKS, comments=[_codex()]) == (True, ["all gates passed"])
    assert _ready(pr=pr, risk=risk, checks=BASE_CHECKS, comments=[_codex(), _marker()]) == (True, ["all gates passed"])


def test_codex_findings_open_or_an_older_head_is_not_ready() -> None:
    ok, why = _ready(comments=[_codex(unresolved=True)])
    assert not ok and any("unresolved" in w for w in why), why
    ok, why = _ready(comments=[_codex(sha=OLD)])
    assert not ok and any("another commit" in w for w in why), why


def test_risky_with_top_review_for_the_head_is_ready() -> None:
    comments = [_codex(), _marker(), _top()]
    assert _ready(pr=RISKY_PR, risk="risky", checks=BASE_CHECKS, comments=comments) == (True, ["all gates passed"])
    assert _ready(pr=RISKY_PR, risk="risky", checks=TOP_CHECKS, comments=comments) == (True, ["all gates passed"])


@pytest.mark.parametrize(
    "top",
    [
        _top(sha=OLD),
        _top(kind="Bot"),
        _top(assoc="NONE"),
        _top(assoc="CONTRIBUTOR"),
    ],
    ids=["old-sha", "bot", "non-collaborator", "contributor"],
)
def test_a_bad_top_review_marker_does_not_block_a_risky_pr(top: dict[str, Any]) -> None:
    assert _ready(pr=RISKY_PR, risk="risky", checks=BASE_CHECKS, comments=[_codex(), _marker(), top]) == (
        True,
        ["all gates passed"],
    )


def test_a_verifier_or_top_review_marker_does_not_block_a_risky_pr() -> None:
    both = _top(body=f"\n<!-- operon-verifier: PASS {HEAD} -->")
    assert _ready(pr=RISKY_PR, risk="risky", checks=BASE_CHECKS, comments=[_codex(), both]) == (True, ["all gates passed"])


@pytest.mark.parametrize(
    ("labels", "risk"),
    [
        ([{"name": "needs-vickey"}], "low-risk"),
        ([{"name": "low-risk"}, {"name": "needs-vickey"}], "low-risk"),
        ([{"name": "risky"}, {"name": "needs-vickey"}], "risky"),
        ([{"name": "low-risk"}], "needs-vickey"),
        ([{"name": "risky"}], "needs-vickey"),
    ],
)
def test_needs_vickey_is_never_ready_even_with_every_check(labels: list[dict[str, str]], risk: str) -> None:
    ok, why = _ready(pr=_pr(labels=labels), risk=risk, checks=TOP_CHECKS, comments=[_codex(), _marker(), _top()])
    assert not ok
    assert any("needs-vickey, not merged by the gate" in w for w in why), why


def _risky(checks: list[dict[str, Any]]) -> tuple[bool, list[str]]:
    return _ready(pr=RISKY_PR, risk="risky", checks=checks)


def _bad(result: tuple[bool, list[str]], reason: str) -> None:
    ok, why = result
    assert not ok
    assert any(reason in w for w in why), why


def test_an_old_marker_comment_alone_no_longer_makes_anything_ready() -> None:
    marker = {
        "user": {"login": "someone", "type": "User"},
        "author_association": "OWNER",
        "body": f"<!-- operon-verifier: PASS {HEAD} -->",
    }
    _bad(_ready(checks=BASE_CHECKS, comments=[marker]), "no Codex review summary")
    assert _ready(checks=BASE_CHECKS, comments=[_codex(), marker]) == (True, ["all gates passed"])


def test_the_verifier_app_check_run_passes() -> None:
    assert _ready(checks=[*BASE_CHECKS, _run(gate.VERIFIER_CHECK, head_sha=HEAD.upper())]) == (True, ["all gates passed"])


def test_an_ordinary_pr_is_ready_without_the_verifier_app_checks() -> None:
    assert _ready(checks=BASE_CHECKS) == (True, ["all gates passed"])
    assert _ready(pr=RISKY_PR, risk="risky", checks=BASE_CHECKS) == (True, ["all gates passed"])


@pytest.mark.parametrize(
    "run",
    [
        _run(gate.VERIFIER_CHECK, app={"slug": "github-actions"}),
        _run(gate.VERIFIER_CHECK, app={"slug": "some-other-app"}),
        _run(gate.VERIFIER_CHECK, app=None),
        _run(gate.VERIFIER_CHECK, app={}),
        _run(gate.VERIFIER_CHECK, app={"slug": gate.VERIFIER_APP_SLUG.upper()}),
        _run(gate.VERIFIER_CHECK, app={"slug": gate.VERIFIER_APP_SLUG, "id": 1}),
        _run(gate.VERIFIER_CHECK, app={"slug": gate.VERIFIER_APP_SLUG}),
        _run(gate.VERIFIER_CHECK, app={"slug": gate.VERIFIER_APP_SLUG, "id": None}),
        _run(gate.VERIFIER_CHECK, app={"slug": gate.VERIFIER_APP_SLUG, "id": str(gate.VERIFIER_APP_ID)}),
        _run(gate.VERIFIER_CHECK, sha=OLD),
        _run(gate.VERIFIER_CHECK, head_sha=None),
        _run(gate.VERIFIER_CHECK, head_sha=""),
        _run("Operon verifier (copy)"),
    ],
    ids=["actions", "other-app", "no-app", "empty-app", "slug-case", "wrong-id", "no-id", "null-id", "string-id", "old-head", "null-head", "empty-head", "other-name"],
)
def test_a_successful_verifier_run_that_is_not_the_app_does_not_block(run: dict[str, Any]) -> None:
    """A successful run that is not the app's pass does not block, and is not required."""
    assert _ready(checks=[*BASE_CHECKS, run]) == (True, ["all gates passed"])


def test_a_successful_verifier_run_without_a_head_sha_does_not_block() -> None:
    run = _run(gate.VERIFIER_CHECK)
    del run["head_sha"]
    assert _ready(checks=[*BASE_CHECKS, run]) == (True, ["all gates passed"])


def test_no_verifier_run_at_all_is_ready() -> None:
    assert _ready(checks=BASE_CHECKS) == (True, ["all gates passed"])


@pytest.mark.parametrize(
    ("over", "reason"),
    [
        ({"conclusion": "failure"}, "check failure: Operon verifier"),
        ({"conclusion": "cancelled"}, "check cancelled: Operon verifier"),
        ({"conclusion": None}, "check None: Operon verifier"),
        ({"status": "in_progress", "conclusion": None}, "still running"),
        ({"status": "queued", "conclusion": None}, "still running"),
    ],
)
def test_a_verifier_run_that_is_not_a_success_is_not_ready(over: dict[str, Any], reason: str) -> None:
    _bad(_ready(checks=[*BASE_CHECKS, _run(gate.VERIFIER_CHECK, **over)]), reason)


@pytest.mark.parametrize("conclusion", ["neutral", "skipped"])
def test_a_neutral_or_skipped_verifier_run_does_not_block(conclusion: str) -> None:
    assert _ready(checks=[*BASE_CHECKS, _run(gate.VERIFIER_CHECK, conclusion=conclusion)]) == (
        True,
        ["all gates passed"],
    )


def test_a_success_from_another_app_does_not_block() -> None:
    other = _run(gate.VERIFIER_CHECK, app={"slug": "github-actions"})
    assert _ready(checks=[*BASE_CHECKS, other]) == (True, ["all gates passed"])


def test_another_app_can_block_but_not_make_a_pr_ready() -> None:
    fake = _run(gate.VERIFIER_CHECK, id=999, app={"slug": "evil"}, conclusion="failure")
    ok, why = _ready(checks=[*GOOD_CHECKS, fake])
    assert not ok and any("failure: Operon verifier" in w for w in why), why  # blocks, as any bad run does


def test_the_newest_verifier_run_wins_a_later_failure_blocks() -> None:
    old = _run(gate.VERIFIER_CHECK, id=1)
    new = _run(gate.VERIFIER_CHECK, id=2, conclusion="failure")
    _bad(_ready(checks=[*BASE_CHECKS, old, new]), "check failure: Operon verifier")
    _bad(_ready(checks=[*BASE_CHECKS, new, old]), "check failure: Operon verifier")  # the order of the list does not matter


def test_an_older_failure_still_blocks_even_when_a_newer_success_exists() -> None:
    """Documented: the loop over all relevant runs fails the PR on any bad run, so with both runs listed the PR is blocked.
    (GitHub's default listing returns only the newest run per name, so in practice a re-post replaces it.)
    The newest-run rule is satisfied here; the generic loop is what blocks."""
    old = _run(gate.VERIFIER_CHECK, id=1, conclusion="failure")
    new = _run(gate.VERIFIER_CHECK, id=2)
    ok, why = _ready(checks=[*BASE_CHECKS, old, new])
    assert not ok
    assert why == ["check failure: Operon verifier"], why


def test_newest_run_is_picked_by_completed_at_when_ids_tie() -> None:
    old = _run(gate.VERIFIER_CHECK, completed_at="2026-01-01T00:00:00Z", conclusion="failure")
    new = _run(gate.VERIFIER_CHECK, completed_at="2026-01-02T00:00:00Z")
    ok, why = _ready(checks=[*BASE_CHECKS, new, old])
    assert why == ["check failure: Operon verifier"], why  # only the generic loop objects, not the newest-run rule


def test_risky_does_not_need_the_top_review_run() -> None:
    assert _risky(BASE_CHECKS) == (True, ["all gates passed"])
    assert _risky(TOP_CHECKS) == (True, ["all gates passed"])


def test_low_risk_does_not_need_the_top_review_run() -> None:
    assert _ready(checks=BASE_CHECKS)[0]


@pytest.mark.parametrize(
    "top",
    [
        _run(gate.TOP_REVIEW_CHECK, sha=OLD),
        _run(gate.TOP_REVIEW_CHECK, head_sha=None),
        _run(gate.TOP_REVIEW_CHECK, app={"slug": "github-actions"}),
        _run(gate.TOP_REVIEW_CHECK, app=None),
    ],
    ids=["old-head", "no-head", "actions", "no-app"],
)
def test_risky_with_a_successful_top_review_that_is_not_the_app_does_not_block(top: dict[str, Any]) -> None:
    assert _risky([*BASE_CHECKS, top]) == (True, ["all gates passed"])


@pytest.mark.parametrize("over", [{"conclusion": "failure"}, {"status": "in_progress", "conclusion": None}])
def test_risky_with_a_top_review_that_is_not_a_success_is_not_ready(over: dict[str, Any]) -> None:
    assert not _risky([*GOOD_CHECKS, _run(gate.TOP_REVIEW_CHECK, **over)])[0]


def test_a_verifier_run_does_not_stand_in_for_the_top_review() -> None:
    assert _risky([*BASE_CHECKS, _run(gate.VERIFIER_CHECK, id=5)]) == (True, ["all gates passed"])


def test_a_top_review_run_does_not_stand_in_for_the_verifier() -> None:
    assert _risky([*BASE_CHECKS, _run(gate.TOP_REVIEW_CHECK)]) == (True, ["all gates passed"])


def test_the_gate_no_longer_reads_markers() -> None:
    assert not hasattr(gate, "VERIFIER_RE") and not hasattr(gate, "TOP_REVIEW_RE")
    assert not hasattr(gate, "OWNER_ASSOCIATIONS")


def test_the_verifier_app_identity_helper_still_recognises_a_real_pass() -> None:
    assert gate._review_check_problems([_run(gate.VERIFIER_CHECK)], HEAD, gate.VERIFIER_CHECK) == []
    assert gate._review_check_problems(BASE_CHECKS, HEAD, gate.VERIFIER_CHECK) == [
        "no 'Operon verifier' check run from the operon-verifier app on the head commit"
    ]


@pytest.mark.parametrize(
    "head",
    [
        {"sha": HEAD, "repo": {"full_name": "fork/r"}},
        {"sha": HEAD, "repo": None},
        {"sha": HEAD},
    ],
    ids=["other-repo", "deleted-repo", "no-repo"],
)
def test_a_fork_pr_is_never_ready(head: dict[str, Any]) -> None:
    ok, why = _ready(pr=_pr(head=head), comments=[_codex(), _marker(), _top()])
    assert not ok
    assert why == ["PR is from a fork"]


def test_merge_ready_requires_a_risk() -> None:
    with pytest.raises(TypeError):
        gate.merge_ready(_pr(), GOOD_CHECKS, [_codex(), _marker()], status=GOOD_STATUS)


def test_cli_low_risk_label_with_a_workflow_file_is_not_ready(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The label says low-risk, but the fresh classification of the files (a workflow) says needs-vickey."""
    paths = {n: tmp_path / f"{n}.json" for n in ("pr", "files", "checks", "comments", "status", "proof")}
    paths["pr"].write_text(json.dumps(_pr()))
    paths["proof"].write_text(json.dumps(GOOD_PROOF))
    paths["files"].write_text(json.dumps([{"filename": "docs/a.md"}, {"filename": ".github/workflows/x.yml", "status": "added"}]))
    paths["checks"].write_text(json.dumps({"check_runs": GOOD_CHECKS}))
    paths["comments"].write_text(json.dumps([_codex(), _marker(), _top()]))
    paths["status"].write_text(json.dumps(GOOD_STATUS))
    args = ["merge-ready"] + [x for n, f in paths.items() for x in (f"--{n}", str(f))]
    assert gate.main(args) == 0
    out = capsys.readouterr()
    assert out.out.strip() == "not-ready"
    assert "needs-vickey, not merged by the gate" in out.err


def test_cli_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    files = tmp_path / "files.json"
    files.write_text(json.dumps([{"filename": "docs/a.md", "status": "modified"}]))
    pr, checks, comments = (tmp_path / n for n in ("pr.json", "checks.json", "comments.json"))
    pr.write_text(json.dumps(_pr()))
    checks.write_text(json.dumps({"check_runs": GOOD_CHECKS}))
    comments.write_text(json.dumps([_codex(), _marker()]))
    assert gate.main(["classify", "--files", str(files)]) == 0
    assert capsys.readouterr().out.strip() == "low-risk"
    status = tmp_path / "status.json"
    status.write_text(json.dumps({"state": "success", "statuses": [{"state": "success"}]}))
    proof = tmp_path / "proof.json"
    proof.write_text(json.dumps(GOOD_PROOF))
    args = ["merge-ready", "--pr", str(pr), "--files", str(files), "--checks", str(checks)]
    args += ["--status", str(status), "--proof", str(proof)]
    assert gate.main([*args, "--comments", str(comments)]) == 0
    assert capsys.readouterr().out.strip() == "ready"
    comments.write_text(json.dumps([_codex()]))
    gate.main([*args, "--comments", str(comments)])
    assert capsys.readouterr().out.strip() == "ready"
    comments.write_text(json.dumps([]))
    gate.main([*args, "--comments", str(comments)])
    assert capsys.readouterr().out.strip() == "not-ready"


def test_classify_still_accepts_the_repo_and_ref_flags_pr_gate_yml_passes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """pr-gate.yml greps `classify --help` for --ref and then passes --repo and --ref; the script ignores them (KAN-343)."""
    files = tmp_path / "files.json"
    files.write_text(json.dumps([{"filename": ".claude/agents/x.md", "status": "modified"}]))
    assert gate.main(["classify", "--files", str(files), "--repo", "o/r", "--ref", "a" * 40]) == 0
    assert capsys.readouterr().out.strip() == "needs-vickey"
    with pytest.raises(SystemExit):
        gate.main(["classify", "--help"])
    assert "--ref" in capsys.readouterr().out


# KAN-320: the real status PR 424 (no dashboard file) got on 2026-12-02 when Vercel's free plan hit its daily limit.
RATE_LIMITED_VERCEL = {
    "context": "Vercel",
    "state": "failure",
    "description": "Deployment rate limited \u2014 retry in 24 hours.",
    "target_url": "https://vercel.com/vickey-kapoors-projects?upgradeToPro=build-rate-limit",
}


def _status(*statuses: dict[str, Any], total: int | None = None) -> dict[str, Any]:
    states = {s["state"] for s in statuses}
    state = "success" if states <= {"success"} else "pending" if "pending" in states else "failure"
    return {"state": state, "statuses": list(statuses), "total_count": len(statuses) if total is None else total}


NO_DASHBOARD = [gate.ChangedFile("src/operon/agent/loop.py"), gate.ChangedFile("docs/a.md")]


def test_a_failed_vercel_status_does_not_block_a_pr_that_changes_no_dashboard_file() -> None:
    assert _ready(status=_status(RATE_LIMITED_VERCEL), files=NO_DASHBOARD) == (True, ["all gates passed"])


@pytest.mark.parametrize(
    "changed",
    [
        gate.ChangedFile("dashboard/app.js"),
        gate.ChangedFile("Dashboard/api/runs.js"),
        gate.ChangedFile("docs/moved.md", "renamed", "dashboard/old.md"),
        gate.ChangedFile("vercel.json", "added"),
        gate.ChangedFile(".vercelignore", "added"),
        gate.ChangedFile("x/.vercel/project.json", "added"),
        gate.ChangedFile("dashboard", "added"),
        gate.ChangedFile("docs/vercel.json", "added"),
        gate.ChangedFile("x/.vercelignore", "added"),
        gate.ChangedFile("dashboard\\app.js"),
    ],
    ids=[
        "dashboard",
        "dashboard-case",
        "renamed-out-of-dashboard",
        "root-vercel-json",
        "vercelignore",
        "dot-vercel",
        "dashboard-itself",
        "nested-vercel-json",
        "nested-vercelignore",
        "backslash-path",
    ],
)
def test_a_failed_vercel_status_still_blocks_a_dashboard_pr(changed: Any) -> None:
    ok, why = _ready(status=_status(RATE_LIMITED_VERCEL), files=[*NO_DASHBOARD, changed])
    assert not ok
    assert "combined status is 'failure'" in why


def test_the_vercel_status_counts_when_the_file_list_is_not_given() -> None:
    ok, why = _ready(status=_status(RATE_LIMITED_VERCEL))
    assert not ok
    assert "combined status is 'failure'" in why


@pytest.mark.parametrize(
    "status",
    [_status(RATE_LIMITED_VERCEL, total=2), {"state": "failure", "statuses": [RATE_LIMITED_VERCEL]}],
    ids=["total-count-larger-than-the-list", "no-total-count"],
)
def test_the_vercel_status_counts_when_the_status_list_may_be_cut_short(status: dict[str, Any]) -> None:
    ok, why = _ready(status=status, files=NO_DASHBOARD)
    assert not ok
    assert "combined status is 'failure'" in why


def test_a_total_count_smaller_than_the_list_still_skips_vercel() -> None:
    """GitHub never sends it, but a list longer than its count is complete, so nothing is hidden."""
    status = _status(RATE_LIMITED_VERCEL, {"context": "ci/other", "state": "success"}, total=1)
    assert _ready(status=status, files=NO_DASHBOARD) == (True, ["all gates passed"])


def test_an_empty_file_list_skips_vercel() -> None:
    """A PR with no changed files cannot change the dashboard build."""
    assert _ready(status=_status(RATE_LIMITED_VERCEL), files=[]) == (True, ["all gates passed"])


def test_a_dashboard_pr_with_no_status_at_all_is_not_held() -> None:
    """KAN-382: builds on push are off, so the head has no Vercel status; GitHub then answers "pending" with an empty list."""
    empty = {"state": "pending", "statuses": [], "total_count": 0}
    assert _ready(status=empty, files=[gate.ChangedFile("dashboard/app.js")]) == (True, ["all gates passed"])


@pytest.mark.parametrize("state", ["pending", "error"])
def test_any_vercel_state_is_left_out_on_a_pr_that_changes_no_dashboard_file(state: str) -> None:
    vercel = {**RATE_LIMITED_VERCEL, "state": state}
    assert _ready(status=_status(vercel), files=NO_DASHBOARD) == (True, ["all gates passed"])


@pytest.mark.parametrize("context", ["vercel", "Vercel \u2013 operon-evals", " Vercel", "Vercel Preview"])
def test_a_status_that_only_looks_like_vercel_still_counts(context: str) -> None:
    ok, why = _ready(status=_status({**RATE_LIMITED_VERCEL, "context": context}), files=NO_DASHBOARD)
    assert not ok
    assert why == [f"commit status {context!r} is 'failure'"]


@pytest.mark.parametrize("total", ["1", True, 1.0, None])
def test_a_total_count_that_is_not_a_whole_number_counts_vercel(total: Any) -> None:
    status = {**_status(RATE_LIMITED_VERCEL), "total_count": total}
    ok, why = _ready(status=status, files=NO_DASHBOARD)
    assert not ok
    assert "combined status is 'failure'" in why


@pytest.mark.parametrize("state", ["failure", "pending", "error"])
def test_other_statuses_still_count_on_a_pr_that_changes_no_dashboard_file(state: str) -> None:
    other = {"context": "ci/other", "state": state}
    ok, why = _ready(status=_status(RATE_LIMITED_VERCEL, other), files=NO_DASHBOARD)
    assert not ok
    assert why == [f"commit status 'ci/other' is {state!r}"]


def test_cli_passes_the_file_list_so_vercel_is_skipped(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    paths = {n: tmp_path / f"{n}.json" for n in ("pr", "files", "checks", "comments", "status", "proof")}
    paths["pr"].write_text(json.dumps(_pr()))
    paths["proof"].write_text(json.dumps(GOOD_PROOF))
    paths["checks"].write_text(json.dumps({"check_runs": GOOD_CHECKS}))
    paths["comments"].write_text(json.dumps([_codex(), _marker()]))
    paths["status"].write_text(json.dumps(_status(RATE_LIMITED_VERCEL)))
    args = ["merge-ready"] + [x for n, f in paths.items() for x in (f"--{n}", str(f))]
    for files, verdict in (([{"filename": "docs/a.md"}], "ready"), ([{"filename": "dashboard/app.js"}], "not-ready")):
        paths["files"].write_text(json.dumps(files))
        assert gate.main(args) == 0
        assert capsys.readouterr().out.strip() == verdict


# KAN-320 drift check: the gate skips the Vercel status when no file under dashboard/ changed. That is only right
# while the Vercel build (Root Directory dashboard/) reads nothing outside that folder.
# "./x", '../x', url(../x), (../x), src=../x
_DASH_REF_RE = re.compile(r"""(?:["'`(]|url\(\s*|=)(\.{1,2}/[^"'`)\s>]*)""")
_DASH_ESCAPES = (
    (re.compile(r"""["'`]\.\.[/\\]?["'`]"""), "a bare '..' path segment"),
    (re.compile(r"process\.cwd\s*\("), "process.cwd()"),
    # Also flags a harmless "file:..." string in dashboard code; rename it rather than loosening this.
    (re.compile(r"""["']file:"""), "a file: dependency"),
    (re.compile(r"""["']link:"""), "a link: dependency"),
)
_DASH_SKIP_TEXT = (".md", ".png", ".jpg", ".jpeg", ".gif", ".ico", ".woff", ".woff2")
# A workspace or monorepo file at the repository root can change how Vercel installs and builds dashboard/.
_ROOT_BUILD_FILES = (
    "package.json",
    "pnpm-workspace.yaml",
    "lerna.json",
    "turbo.json",
    "nx.json",
    ".npmrc",
    ".nvmrc",
    ".node-version",
    ".tool-versions",
    ".yarnrc.yml",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "bun.lockb",
)


def _dashboard_build_leaks(root: Path, tracked: list[tuple[str, str]]) -> list[str]:
    """What could let a change outside ``dashboard/`` change the Vercel build. ``tracked`` is ``(git mode, path)``
    for every tracked file under ``dashboard/``. A symlink (120000) or submodule (160000) there, a workspace file at
    the root, or any path in a dashboard file that leaves the folder counts. Absolute paths are not checked: they do
    not point into the repository, so no PR file can change what they read. It is a drift check for honest
    changes: a backslash path or one built from pieces at run time is not caught."""
    dash = (root / "dashboard").resolve()
    kinds = {"120000": "symlink", "160000": "submodule"}
    leaks = [f"{rel}: {kinds[mode]}" for mode, rel in tracked if mode in kinds]
    leaks += [f"{name} at the repository root" for name in _ROOT_BUILD_FILES if (root / name).exists()]
    for mode, rel in tracked:
        if mode in kinds or rel.lower().endswith(_DASH_SKIP_TEXT):
            continue
        path = root / rel
        text = path.read_text(encoding="utf-8", errors="replace")
        for ref in _DASH_REF_RE.findall(text):
            target = (path.parent / ref).resolve()
            if target != dash and dash not in target.parents:
                leaks.append(f"{rel}: {ref}")
        leaks += [f"{rel}: {what}" for regex, what in _DASH_ESCAPES if regex.search(text)]
    return leaks


def test_the_dashboard_build_reads_nothing_outside_its_folder() -> None:
    """Drift check for KAN-320 (see ``_dashboard_build_leaks``)."""
    if not (ROOT / ".git").exists():
        pytest.skip("needs a git checkout to list the tracked dashboard files")
    listed = subprocess.run(
        ["git", "ls-files", "-s", "-z", "dashboard"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split("\0")
    tracked = [(entry.split()[0], entry.split("\t", 1)[1]) for entry in listed if entry]
    assert tracked, "no tracked files under dashboard/"
    assert _dashboard_build_leaks(ROOT, tracked) == []


@pytest.mark.parametrize(
    ("name", "content", "expected"),
    [
        ("app.js", 'import x from "../../scripts/x.js";', "../../scripts/x.js"),
        ("api/a.js", 'import { db } from "../../server/db.js";', "../../server/db.js"),
        ("style.css", "body { background: url(../../logo.png); }", "../../logo.png"),
        ("app.js", 'const p = path.join(__dirname, "..", "x");', "bare '..'"),
        ("app.js", "const p = process.cwd();", "process.cwd()"),
        ("package.json", '{"dependencies": {"x": "file:../x"}}', "file: dependency"),
        ("page.tsx", 'import y from "../../y";', "../../y"),
        ("index.html", "<script src=../../x.js></script>", "../../x.js"),
        ("package-lock.json", '{"packages": {"x": {"resolved": "file:../x"}}}', "file: dependency"),
    ],
)
def test_the_dashboard_check_spots_a_path_that_leaves_the_folder(
    tmp_path: Path, name: str, content: str, expected: str
) -> None:
    (tmp_path / "dashboard" / "api").mkdir(parents=True)
    (tmp_path / "dashboard" / "server").mkdir()
    (tmp_path / "dashboard" / name).write_text(content)
    leaks = _dashboard_build_leaks(tmp_path, [("100644", f"dashboard/{name}")])
    assert any(expected in leak for leak in leaks), leaks


def test_the_dashboard_check_passes_paths_inside_and_flags_links_and_root_workspaces(tmp_path: Path) -> None:
    (tmp_path / "dashboard" / "api").mkdir(parents=True)
    (tmp_path / "dashboard" / "api" / "a.js").write_text('import { db } from "../server/db.js"; fetch("/api/runs");')
    assert _dashboard_build_leaks(tmp_path, [("100644", "dashboard/api/a.js")]) == []
    links = [("120000", "dashboard/l"), ("160000", "dashboard/sub")]
    assert _dashboard_build_leaks(tmp_path, links) == ["dashboard/l: symlink", "dashboard/sub: submodule"]
    (tmp_path / "package.json").write_text("{}")
    (tmp_path / ".npmrc").write_text("")
    assert _dashboard_build_leaks(tmp_path, []) == [
        "package.json at the repository root",
        ".npmrc at the repository root",
    ]


def _tracked_paths() -> list[str]:
    skip = {".git", ".venv", "node_modules", "__pycache__", ".var", ".claude"}
    return [
        p.relative_to(ROOT).as_posix()
        for p in ROOT.rglob("*")
        if p.is_file() and not skip.intersection(p.relative_to(ROOT).parts)
    ]


@pytest.mark.parametrize("pattern", gate.RISKY_PATTERNS)
def test_every_risky_pattern_matches_something(pattern: str) -> None:
    """A renamed safety-gate module must not silently fall off the risky list."""
    assert any(gate._matches(pattern, p) for p in _tracked_paths()), pattern


# No composite action is committed yet; a new action file in the folder is still needs-vickey.
# KAN-343: GitHub reads .github/CODEOWNERS first, so no CODEOWNERS or docs/CODEOWNERS is committed; adding one is needs-vickey.
PAID_RUN_MAY_BE_EMPTY: tuple[str, ...] = (".github/actions/**", "CODEOWNERS", "docs/CODEOWNERS")


@pytest.mark.parametrize("pattern", gate.PAID_RUN_PATTERNS)
def test_every_paid_run_pattern_matches_a_real_file(pattern: str) -> None:
    """A renamed price table or model file must not silently fall off the needs-vickey list."""
    if pattern in PAID_RUN_MAY_BE_EMPTY:
        return
    assert any(gate._matches(pattern, p) for p in _tracked_paths()), pattern


@pytest.mark.parametrize(
    "path",
    [
        "src/operon/agent/backends/model_adapter/transports/openai_compat.py",
        "src/operon/agent/backends/model_adapter/transports/new_transport.py",
        "src/operon/api/run_usage.py",
        "src/operon/api/run_usage/__init__.py",
        "src/operon/models/usage/__init__.py",
        "src/operon/models/catalog.py",  # KAN-377: decides which file the cost cap's prices come from
        "src/operon/models/catalog/__init__.py",
        "src/operon/core/settings/__init__.py",
        "src/operon/api/runtime_config/__init__.py",
        "src/operon/api/runtime/services/__init__.py",
        "src/operon/agent/backends/model_adapter/registry/__init__.py",
    ],
)
def test_kan_230_paths_are_paid_run(path: str) -> None:
    assert gate.is_paid_run_path(path), path
    risk, _ = gate.classify([CF(path)], is_fork=False)
    assert risk == "needs-vickey"
    risk, _ = gate.classify([CF(path, "added")], is_fork=False)
    assert risk == "needs-vickey"


@pytest.mark.parametrize(
    "path",
    [
        "infra/gcp/main.tf",
        "infra/gcp/iam.tf",
        "infra/gcp/startup.sh",
        "infra/gcp/bootstrap/main.tf",
        "infra/gcp/.terraform.lock.hcl",
        "Infra/GCP/main.tf",
        "infra/aws/new.tf",
        "infra",
        "docs/../infra/x.tf",
        "infra\\gcp\\main.tf",
    ],
)
def test_kan_279_terraform_infra_waits_for_vickey(path: str) -> None:
    # A change to the cloud infrastructure (VM size, permissions, auto-stop) decides cost and access: it is
    # needs-vickey, whether the file is edited, added, removed, or renamed or copied in or out of infra/.
    assert gate.is_paid_run_path(path), path
    for status in ("modified", "added", "removed"):
        risk, _ = gate.classify([CF(path, status)], is_fork=False)
        assert risk == "needs-vickey", (path, status)
    for status in ("renamed", "copied"):
        risk, _ = gate.classify([CF("docs/old.tf", status, path)], is_fork=False)
        assert risk == "needs-vickey", (path, status, "out of infra")
        risk, _ = gate.classify([CF(path, status, "docs/old.tf")], is_fork=False)
        assert risk == "needs-vickey", (path, status, "into infra")


@pytest.mark.parametrize(
    "path", ["infrastructure/main.tf", "docs/infra/main.tf", "infra.tf", "src/operon/infra/x.py", "terraform/main.tf"]
)
def test_kan_279_only_the_infra_folder_waits(path: str) -> None:
    # The infra/** pattern must not catch look-alike paths outside the folder.
    assert not gate.is_paid_run_path(path), path
    risk, _ = gate.classify([CF(path)], is_fork=False)
    assert risk != "needs-vickey", path


def _label_description_problem(call: str) -> str | None:
    """Why this ``gh label create|edit`` call's description can't be shown to fit GitHub's 100 limit, or None."""
    if re.search(r"(?<!\S)-d(?=[\s=])", call):
        return "short -d flag (gh uses the last description, which this check would not measure)"
    count = call.count("--description")
    if count == 0:
        # An edit that leaves the description alone is fine; a create must set one this check can measure.
        return None if call.startswith("gh label edit") else "no --description"
    if count > 1:
        return "more than one --description"
    # The lookahead refuses a glued-on second string ("a""b", "a"b), whose real length this regex would not see.
    m = re.search(r"""--description[ =](?:"([^"]*)"|'([^']*)')(?=\s|$)""", call)
    if not m:
        return "description is not one quoted literal"
    desc = m.group(1) if m.group(1) is not None else m.group(2)
    # A variable, a command substitution or an escaped quote would hide the real length.
    if any(c in desc for c in "$`\\"):
        return "description is not a plain literal"
    if len(desc) > 100:
        return f"description is {len(desc)} characters, over GitHub's 100"
    return None


def _label_calls(text: str) -> list[str]:
    text = text.replace("\\\n", " ")  # join shell line continuations
    return re.findall(r"gh label (?:create|edit)[^\n]*", text)


def test_workflow_label_descriptions_fit_githubs_limit() -> None:
    # GitHub refuses a label description over 100 characters (HTTP 422), which failed the PR gate's "Label PR" job
    # when KAN-279 first lengthened the needs-vickey description. Labels made through `gh api .../labels` are not
    # covered; the workflows make labels only with `gh label`.
    found = 0
    for wf in sorted((ROOT / ".github" / "workflows").glob("*.y*ml")):
        text = wf.read_text(encoding="utf-8")
        assert not re.search(r"gh api[^\n]*/labels", text), (wf.name, "labels made through gh api are not measured")
        for call in _label_calls(text):
            assert _label_description_problem(call) is None, (wf.name, _label_description_problem(call), call)
            found += 1
    assert found >= 6, f"expected the 6 gh label create calls in the workflows, found {found}"


@pytest.mark.parametrize(
    "call",
    [
        'gh label create x --description "' + "a" * 101 + '" --force',
        "gh label create x --description '" + "a" * 101 + "'",
        'gh label create x --description="' + "a" * 101 + '"',
        'gh label create x --description "a" -d "' + "a" * 101 + '"',
        'gh label create x -d "' + "a" * 101 + '"',
        'gh label create x --description "a" --description "' + "a" * 101 + '"',
        'gh label create x --description "$DESC"',
        'gh label create x --description "`cat f`"',
        'gh label create x --description "a\\"b"',
        'gh label create x --description "a""' + "a" * 101 + '"',
        'gh label create x --description "a"' + "a" * 101,
        'gh label create x --color B60205',
        'gh label edit x --description "' + "a" * 101 + '"',
        'gh label edit x -d "' + "a" * 101 + '"',
    ],
)
def test_label_description_check_refuses_what_it_cannot_measure(call: str) -> None:
    assert _label_description_problem(call) is not None, call


@pytest.mark.parametrize(
    "call",
    [
        'gh label create x --repo "$REPO" --color B60205 --description "' + "a" * 100 + '" --force',
        "gh label create x --description='short'",
        'gh label edit x --color B60205',
    ],
)
def test_label_description_check_accepts_a_plain_short_literal(call: str) -> None:
    assert _label_description_problem(call) is None, call


def test_label_calls_join_line_continuations() -> None:
    calls = _label_calls('gh label create x \\\n  --description "a"\ngh label edit y -d "b"\n')
    assert len(calls) == 2 and "--description" in calls[0], calls


def test_merging_md_lists_every_paid_run_pattern() -> None:
    """The rule in docs/merging.md and the gate's list must agree."""
    text = (ROOT / "docs" / "merging.md").read_text(encoding="utf-8")
    section = text[text.index("**Paid-run exception") :]
    section = section[: section.index("\n- **")]
    named = {m.casefold() for m in re.findall(r"`([^`]+)`", section)}
    for pattern in gate.PAID_RUN_PATTERNS:
        assert pattern.casefold() in named, pattern
    assert "evals/recordings/" in named and "JSON recordings under `evals/recordings/`" in section
    assert gate.PAID_RUN_EXEMPT == ("evals/recordings/*.json",)
    assert "Only a PR that could start or change a paid run, change the merge" in text
    assert "or change a Claude Code config file waits for Vickey" in " ".join(text.split())
    assert "rules files" in section and "risky" in section.casefold()


@pytest.mark.parametrize(
    "path",
    [
        "CLAUDE.md",
        "AGENTS.md",
        "docs/CLAUDE-CODE-REFERENCE.md",
        "docs/CLAUDE.md",
        "tests/integration/CLAUDE.md",
        "docs/merging.md",
        "docs/lessons/agent.md",
        "docs/commands.md",
        "docs/benchmarks-reference.md",
        "src/operon/agents.md",
        "a/b/c/AGENTS.md",
    ],
)
def test_rules_files_are_risky_not_needs_vickey(path: str) -> None:
    """KAN-231: the rules files are risky, so the gate may merge them itself once CI and Codex are clean."""
    assert not gate.is_paid_run_path(path)
    assert gate.classify([CF(path)], is_fork=False)[0] == "risky"


def test_evals_claude_md_is_risky_as_docs_and_a_rules_file() -> None:
    assert gate.classify([CF("evals/CLAUDE.md")], is_fork=False)[0] == "risky"


@pytest.mark.parametrize(
    "path",
    [
        ".github/workflows/benchmark.yml",
        ".github/workflows/grounding.yml",
        ".github/workflows/osworld-bench.yml",
        ".github/workflows/osworld-v2-bench.yml",
        ".github/workflows/waa-bench.yml",
        ".github/workflows/osworld-full-bench.yml",
        ".github/workflows/osworld-vm-start.yml",
        ".github/workflows/osworld-vm-stop.yml",
        ".github/workflows/mind2web.yml",
        ".github/workflows/webarena.yml",
        ".github/workflows/sanity.yml",
        ".github/workflows/sanity-free.yml",
        ".github/workflows/webgames.yml",
        ".github/workflows/vpi-bench.yml",
        ".github/workflows/run-room-live.yml",
        ".github/workflows/pr-gate.yml",
        ".github/workflows/gate-dryrun-called.yml",
        ".github/workflows/brand-new.yml",
        ".github/actions/foo/action.yml",
        ".github/actions/foo/run.sh",
        ".github/Workflows/CI.YML",
        "scripts/pr_gate.py",
        "scripts/gate_common.py",
        "scripts/post_review_check.py",
        "tests/ci/test_pr_gate.py",
        "scripts/bench-runners/x.sh",
        "evals/x.py",
    ],
)
def test_every_workflow_and_action_file_and_the_merge_check_need_vickey(path: str) -> None:
    """KAN-231 (Vickey, 2026-11-26): a workflow can start a paid run on its own, so no workflow is inspected, all wait."""
    for status in ("modified", "added", "removed"):
        assert gate.classify([CF(path, status)], is_fork=False)[0] == "needs-vickey", (path, status)


def test_a_ci_change_is_risky_whatever_its_text_and_a_paid_workflow_change_waits(tmp_path: Path) -> None:
    """The content of the workflow does not matter: no regex can see gh workflow run, a reusable workflow or a wider token.

    A free workflow (WORKFLOWS_FREE) is risky by its file name; the patch text is never read (KAN-319).
    """
    for patch in ("+  K: ${{ secrets.GEMINI_API_KEY }}", "+      - run: echo hello", "+  run: gh workflow run osworld-bench.yml"):
        f = tmp_path / "files.json"
        f.write_text(json.dumps([{"filename": ".github/workflows/ci.yml", "status": "modified", "patch": patch}]))
        assert gate.classify(gate._files(str(f)), False)[0] == "risky"
        f.write_text(json.dumps([{"filename": ".github/workflows/pr-gate.yml", "status": "modified", "patch": patch}]))
        assert gate.classify(gate._files(str(f)), False)[0] == "needs-vickey"


@pytest.mark.parametrize(
    "path",
    [
        ".github/dependabot.yml",
        ".github/pull_request_template.md",
        ".github/ISSUE_TEMPLATE/bug.md",
        ".github/ISSUE_TEMPLATE/config.yml",
        ".github/FUNDING.yml",
    ],
)
def test_other_github_settings_files_are_risky_not_needs_vickey(path: str) -> None:
    assert not gate.is_paid_run_path(path)
    for status in ("modified", "added"):
        assert gate.classify([CF(path, status)], is_fork=False)[0] == "risky", (path, status)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (".github/workflows/x.yml", "docs/x.yml"),
        ("docs/x.yml", ".github/workflows/x.yml"),
        (".github/actions/a/action.yml", "docs/a.md"),
        (".github/workflows/x.yml", ".github/dependabot.yml"),
        (".github/dependabot.yml", ".github/workflows/x.yml"),
    ],
)
def test_a_rename_into_or_out_of_workflows_needs_vickey(old: str, new: str) -> None:
    f = CF(new, "renamed", previous_filename=old)
    assert gate.classify([f], is_fork=False)[0] == "needs-vickey"


@pytest.mark.parametrize(
    "path",
    [
        ".claude/settings.json",
        ".claude/skills/x/SKILL.md",
        ".claude/agents/x.md",
        ".claude/agents/sub/x.md",
        ".claude/agents/x.txt",
        ".claude/agents",
        ".claude/agents/../settings.json",
        ".Claude/Settings.json",
        "src/.claude/settings.json",
        ".mcp.json",
        "docs/.mcp.json",
        ".github/workflows",
        ".github/actions",
    ],
)
def test_claude_dir_mcp_json_and_bare_workflow_dirs_need_vickey(path: str) -> None:
    for status in ("modified", "added", "removed"):
        assert gate.classify([CF(path, status)], False)[0] == "needs-vickey", (path, status)


PIPELINE_SKILL = ".claude/skills/pipeline/SKILL.md"


def test_kan_343_every_claude_change_waits_for_vickey() -> None:
    """CODEOWNERS owns all of .claude/, so no file in it (plain agent, safe skill file, nested) is a risky PR (KAN-343)."""
    for path in (
        ".claude/agents/x.md",
        ".claude/agents/lookalike.md",
        ".claude/agents/verifier.md",
        ".Claude/Agents/x.MD",
        PIPELINE_SKILL,
        ".claude/skills/pipeline/notes.md",
        "src/.claude/x.md",
        ".mcp.json",
    ):
        for status in ("added", "modified", "removed"):
            risk, reasons = gate.classify([CF(path, status)], is_fork=False)
            assert risk == "needs-vickey", (path, status)
            assert any(".claude config" in r for r in reasons), (path, status, reasons)
    for old, new in ((".claude/agents/a.md", "docs/a.md"), ("docs/a.md", ".claude/agents/a.md")):
        assert gate.classify([CF(new, "renamed", previous_filename=old)], False)[0] == "needs-vickey", (old, new)


def test_a_rename_out_of_claude_agents_needs_vickey() -> None:
    f = CF("docs/a.md", "renamed", previous_filename=".claude/agents/a.md")
    assert gate.classify([f], False)[0] == "needs-vickey"


def test_a_rename_into_claude_needs_vickey() -> None:
    f = CF(".claude/settings.json", "renamed", previous_filename="docs/a.md")
    assert gate.classify([f], False)[0] == "needs-vickey"


def test_every_tracked_claude_file_is_an_ordinary_file() -> None:
    import subprocess

    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=False)
    if out.returncode != 0:
        pytest.skip("not a git checkout")
    staged = subprocess.run(["git", "ls-files", "-s", "-z", ".claude"], cwd=ROOT, capture_output=True, check=False)
    for rec in filter(None, staged.stdout.decode().split("\0")):
        meta, _, name = rec.partition("\t")
        assert meta.split()[0] == "100644", f"{name}: a tracked .claude file must be an ordinary file (mode 100644)"
    tracked = [p for p in out.stdout.decode().split("\0") if p and (".claude" in p.split("/") or p.endswith(".mcp.json"))]
    for p in tracked:
        assert gate.classify([CF(p, "modified")], False)[0] == "needs-vickey", p
    assert any(p.startswith(".claude/agents/") for p in tracked)


def test_only_agents_and_the_pipeline_skill_are_committed_under_claude() -> None:
    tracked = [p for p in _git_tracked_paths() if ".claude" in p.split("/")]
    for p in tracked:
        if p == PIPELINE_SKILL:
            continue
        m = re.fullmatch(r"\.claude/agents/(\w+)\.md", p)
        assert m, f"{p}: only .claude/agents/<word>.md and {PIPELINE_SKILL} may be committed under .claude/"
        named = re.search(r"^name: (\S.*)$", (ROOT / p).read_text(encoding="utf-8").split("\n---", 1)[0], re.M)
        assert named and named.group(1) == m.group(1), f"{p}: frontmatter name must equal the file name"
    assert any(p.startswith(".claude/agents/") for p in tracked)


def test_a_rename_between_other_github_files_is_risky() -> None:
    f = CF(".github/a.yml", "renamed", previous_filename=".github/dependabot.yml")
    assert gate.classify([f], is_fork=False)[0] == "risky"


def test_files_json_status_and_previous_filename_reach_the_classifier(tmp_path: Path) -> None:
    f = tmp_path / "files.json"
    f.write_text(json.dumps([{"filename": "docs/x.yml", "status": "renamed", "previous_filename": ".github/workflows/x.yml"}]))
    assert gate.classify(gate._files(str(f)), False)[0] == "needs-vickey"


def test_the_content_check_is_gone() -> None:
    assert not hasattr(gate, "workflow_needs_vickey")


def test_pr_gate_header_says_the_label_is_advisory() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "The label is advisory" in text and "the classifier that judges a PR is never the PR's own copy" not in text


def test_merging_md_hand_merge_needs_a_fresh_classify_and_lists_the_split() -> None:
    text = (ROOT / "docs" / "merging.md").read_text(encoding="utf-8")
    assert "has first run main's `scripts/pr_gate.py classify`" in text
    assert "Waits for Vickey (`needs-vickey`)" in text and "Risky, not Vickey:" in text
    assert "Fable reviews only needs-vickey PRs" in text
    assert "Only a PR that could start or change a paid run" in text


def test_safety_gate_modules_are_listed_explicitly() -> None:
    for path in (
        "src/operon/agent/policy/trust_gate.py",  # trust gate, permission modes
        "src/operon/agent/policy/file_guard.py",
        "src/operon/agent/loop.py",  # OCR trust gate, confidence gate, thrash pause, secret-type gate
        "src/operon/executor/desktop.py",  # visual servo
        "src/operon/executor/linux_desktop.py",
        "src/operon/core/urls.py",  # is_web_url
        "src/operon/core/launch_env.py",
        "src/operon/environments/__init__.py",
        "src/operon/core/runtime.py",
        "src/operon/agent/control.py",
        "src/operon/api/ws_stream.py",
        "src/operon/api/stream_tokens.py",
        "src/operon/api/routes/browser.py",
        "src/operon/agent/backends/base.py",
        "src/operon/agent/actions/translation.py",
        "src/operon/models/policy.py",
        "src/operon/__init__.py",
        "src/operon/api/runtime/events.py",
        "src/operon/store/run_store.py",
        "src/operon/agent/perception/service.py",
        "src/operon/agent/app_catalog.py",
        "src/operon/agent/actions/zoom.py",
        "src/operon/agent/hitl.py",
        "src/operon/core/paths.py",
        "src/operon/api/observer.py",
        "src/operon/api/dependencies.py",
        "src/operon/store/checkpoints.py",
        "src/operon/cli.py",
        "src/operon/clients/gemini.py",
        "src/operon/browser/manager.py",
    ):
        assert (ROOT / path).is_file(), path
        assert gate.is_risky_path(path), path


WORKFLOW = ROOT / ".github" / "workflows" / "pr-gate.yml"


def _wf() -> dict[Any, Any]:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def test_workflow_uses_pull_request_and_pinned_actions() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "pull_request_target" not in text.replace("Never pull_request_target", "")
    wf = _wf()
    assert "pull_request" in wf[True]  # YAML reads the key `on` as True
    for line in re.findall(r"^\s*- uses: (\S+)", text, flags=re.MULTILINE):
        assert re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", line), line
    checkouts = [s for j in wf["jobs"].values() for s in j["steps"] if "checkout" in s.get("uses", "")]
    assert checkouts
    assert all(s["with"]["persist-credentials"] is False for s in checkouts)
    assert all("permissions" in j for j in wf["jobs"].values())


def test_only_main_can_merge() -> None:
    """The sweep runs main's workflow and script only (schedule and dispatch both set github.ref)."""
    assert _wf()["jobs"]["sweep"]["if"].startswith("github.ref == 'refs/heads/main' &&")


def test_workflow_triggers_list_main_only() -> None:
    for name in ("ci.yml", "red-test.yml", "pr-gate.yml"):
        on = yaml.safe_load((ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8"))[True]
        for key in ("push", "pull_request"):
            block = on.get(key)
            if not isinstance(block, dict) or "branches" not in block:
                continue
            assert block["branches"] == ["main"], (name, key)


def test_dashboard_import_names_current_paid_workflows() -> None:
    text = (ROOT / ".github" / "workflows" / "dashboard-data.yml").read_text(encoding="utf-8")
    line = next(ln for ln in text.splitlines() if ln.rstrip().endswith('&& head_sha=""'))
    assert "Run Operon on test tasks (paid)" in line
    for banned in (
        "Benchmark batch",
        "Nightly benchmark run",
        '[ "$workflow" = "Benchmark" ]',
        "Run click-accuracy test (engine)",
        "Run OSWorld test tasks (own VM)",
        "Run Online-Mind2Web web tasks (engine)",
        "Run WebArena-Verified web tasks (engine)",
        "Run WebGames browser puzzles (engine)",
        "Run VPI-Bench trick pages (engine)",
        "Run OSWorld 2.0 test tasks (own VM)",
        "Run Windows Agent Arena test tasks (own VM)",
        "Run OSWorld full list, one part (own VM)",
    ):
        assert banned not in line, banned


def test_daily_note_searches_merged_by_date() -> None:
    run = next(s["run"] for s in _wf()["jobs"]["daily"]["steps"] if "run" in s)
    assert 'gh pr list --repo "$REPO" --state merged --search "merged:>=$cutoff"' in run


def test_merge_is_behind_the_variable_and_pinned_to_the_head() -> None:
    wf = _wf()
    assert wf["jobs"]["sweep"]["env"]["AUTO_MERGE"] == "${{ vars.OPERON_AUTO_MERGE }}"
    run = next(s["run"] for s in wf["jobs"]["sweep"]["steps"] if "run" in s)
    assert 'if [ "$AUTO_MERGE" = on ]' in run
    merges = re.findall(r"gh pr merge .*", run)
    assert len(merges) == 1
    assert "--squash --match-head-commit" in merges[0]
    assert "--auto" not in merges[0]
    assert "gh pr merge" not in json.dumps([j for k, j in wf["jobs"].items() if k != "sweep"])


def _sweep_run() -> str:
    return next(s["run"] for s in _wf()["jobs"]["sweep"]["steps"] if "run" in s)


def test_sweep_lists_low_risk_and_risky_but_never_needs_vickey() -> None:
    lists = re.findall(r"gh pr list [^\n]*", _sweep_run())
    labels = [label for line in lists for label in re.findall(r"--label (\S+)", line)]
    assert sorted(labels) == ["low-risk", "risky"]
    assert not any("needs-vickey" in line for line in lists)


def test_label_step_removes_the_other_two_labels() -> None:
    run = next(s["run"] for s in _wf()["jobs"]["label"]["steps"] if "run" in s)
    cases = dict(re.findall(r"^\s*([\w*-]+)\) (add=[^;]+; r1=[^;]+; r2=[^;]+) ;;", run, flags=re.MULTILINE))
    assert set(cases) == {"low-risk", "needs-vickey", "*"}
    for spec in cases.values():
        values = dict(kv.split("=") for kv in spec.split("; "))
        assert {values["add"], values["r1"], values["r2"]} == {"low-risk", "risky", "needs-vickey"}
    edit = re.findall(r"gh pr edit [^\n]*", run)
    assert '--add-label "$add" --remove-label "$r1" --remove-label "$r2"' in edit[0]


def test_label_step_drops_a_stale_paid_run_label() -> None:
    """The label used to be called paid-run: old PRs lose it, and the label is never added again."""
    run = next(s["run"] for s in _wf()["jobs"]["label"]["steps"] if "run" in s)
    edit = re.findall(r"gh pr edit [^\n]*", run)
    assert len(edit) == 2
    assert edit[1].endswith("--remove-label paid-run")
    assert "gh pr view" in run and "grep -qx paid-run" in run
    assert not any("--add-label paid-run" in e for e in edit)
    assert "add=paid-run" not in run and "--add-label" not in edit[1]


@pytest.mark.parametrize("risk", ["low-risk", "risky"])
def test_a_stale_paid_run_label_still_blocks_a_merge(risk: str) -> None:
    ok, why = _ready(pr=_pr(labels=[{"name": risk}, {"name": "paid-run"}]), risk=risk, comments=[_codex(), _marker(), _top()])
    assert not ok and any("needs-vickey, not merged by the gate" in w for w in why), why


def test_no_pr_controlled_text_in_run_scripts() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    for run in re.findall(r"run: \|\n((?:\s{10,}.*\n)+)", text):
        for bad in ("github.event.pull_request.title", "head_ref", "github.head_ref", "comment.body", "${{"):
            assert bad not in run, bad


# KAN-229: one word ("pause") stops all auto-work: an open issue labelled auto-work-paused.
def _issue(*labels: str, **extra: Any) -> dict[str, Any]:
    return {"number": 1, "state": "open", "labels": [{"name": n} for n in labels], **extra}


def test_paused_when_an_open_issue_has_the_label() -> None:
    assert gate.is_paused([_issue("auto-work-paused")])
    assert gate.is_paused([_issue("bug"), _issue("bug", "Auto-Work-Paused")])  # case-insensitive


def test_not_paused_without_an_open_labelled_issue() -> None:
    assert not gate.is_paused([])
    assert not gate.is_paused([_issue("bug"), _issue()])
    assert not gate.is_paused([_issue("auto-work-paused", state="closed")])


def test_a_pull_request_with_the_label_does_not_pause() -> None:
    """The issues API also lists pull requests; they carry a pull_request key."""
    assert not gate.is_paused([_issue("auto-work-paused", pull_request={"url": "x"})])
    assert gate.is_paused([_issue("auto-work-paused", pull_request={"url": "x"}), _issue("auto-work-paused")])


def test_pause_lookup_failure_counts_as_paused(tmp_path: Path) -> None:
    assert gate.paused_from_file(str(tmp_path / "missing.json"))
    bad = tmp_path / "bad.json"
    bad.write_text("not json", encoding="utf-8")
    assert gate.paused_from_file(str(bad))
    bad.write_text('{"message": "rate limited"}', encoding="utf-8")
    assert gate.paused_from_file(str(bad))
    bad.write_text("[1]", encoding="utf-8")
    assert gate.paused_from_file(str(bad))


def test_cli_paused_prints_paused_or_running(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    f = tmp_path / "issues.json"
    f.write_text(json.dumps([_issue("auto-work-paused")]), encoding="utf-8")
    assert gate.main(["paused", "--issues", str(f)]) == 0
    assert capsys.readouterr().out.strip() == "paused"
    f.write_text("[]", encoding="utf-8")
    assert gate.main(["paused", "--issues", str(f)]) == 0
    assert capsys.readouterr().out.strip() == "running"


def test_sweep_checks_the_pause_before_it_merges_or_notes() -> None:
    run = _sweep_run()
    check = run.index("pr_gate.py paused")
    assert check < run.index("gh pr merge") and check < run.index("gh pr comment") and check < run.index("gh pr list")
    assert "Auto-work is paused" in run
    assert "|| echo paused" in run and "rm -f" in run  # fail closed
    assert _wf()["jobs"]["sweep"]["permissions"]["issues"] == "read"
    # Reading a workflow run needs actions: read. Write stays on start-main-ci, which is what starts ci.yml (KAN-283).
    assert _wf()["jobs"]["sweep"]["permissions"]["actions"] == "read"
    assert _wf()["jobs"]["start-main-ci"]["permissions"] == {"actions": "write", "contents": "read"}


def test_sweep_starts_from_events_and_keeps_the_timers() -> None:
    """KAN-283: CI finishing and review markers start the sweep; schedules and dispatch stay as backups."""
    on = _wf()[True]
    names = ["Check code (tests, lint, types)", "Security", "Red test"]
    assert on["workflow_run"]["workflows"] == names
    assert on["workflow_run"]["types"] == ["completed"]
    assert on["issue_comment"]["types"] == ["created", "edited"]
    assert [x["cron"] for x in on["schedule"]] == ["*/30 * * * *", "17 6 * * *"]
    assert "workflow_dispatch" in on and "pull_request" in on
    files = ["ci.yml", "security.yml", "red-test.yml"]
    on_disk = [yaml.safe_load((ROOT / ".github" / "workflows" / f).read_text(encoding="utf-8"))["name"] for f in files]
    assert on_disk == names  # a rename must not silently break the trigger


def test_sweep_if_allows_only_pr_ci_and_trusted_pass_markers() -> None:
    jobs = _wf()["jobs"]
    cond = jobs["sweep"]["if"]
    assert cond.startswith("github.ref == 'refs/heads/main' && (")
    for needle in (
        "github.event.workflow_run.event == 'pull_request'",
        # gh workflow run is workflow_dispatch. Checks dispatched for an updated branch (head not main)
        # must start a sweep; a dispatch on main (start-main-ci) must not.
        "github.event.workflow_run.event == 'workflow_dispatch'",
        "github.event.workflow_run.head_branch != 'main'",
        "operon-verifier: PASS",
        "operon-top-review: PASS",
        "author_association",
    ):
        assert needle in cond, needle
    assert "github.event_name == 'pull_request'" in jobs["label"]["if"]
    assert "github.event_name == 'schedule'" in jobs["daily"]["if"]
    assert "'17 6 * * *'" in jobs["daily"]["if"]


def _parens_outside_quotes(expr: str) -> int:
    depth = 0
    quote: str | None = None
    for char in expr:
        if quote:
            if char == quote:
                quote = None
            continue
        if char in "'\"":
            quote = char
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            assert depth >= 0, expr
    return depth


def test_sweep_starts_on_a_codex_receipt_or_a_trusted_real_check_comment() -> None:
    """A Codex receipt or a trusted Real check comment starts the sweep; the gate's own note does not."""
    cond = _wf()["jobs"]["sweep"]["if"]
    assert _parens_outside_quotes(cond) == 0
    arm = cond.split("github.event_name == 'issue_comment'", 1)[1]
    assert "github.event.issue.pull_request" in arm
    assert arm.index("author_association") < arm.index("Real check:")
    assert arm.index("Real check:") < arm.index(gate.CODEX_BOT)
    assert arm.index(gate.CODEX_BOT) < arm.index("codex-review-receipt:v1")
    assert "operon-verifier: PASS" in arm and "operon-top-review: PASS" in arm
    # The receipt arm is the bot login, not the trusted-association list.
    assert "github.event.comment.user.login == '%s'" % gate.CODEX_BOT in arm


def _job_run(name: str) -> str:
    return next(s["run"] for s in _wf()["jobs"][name]["steps"] if "run" in s)


def _gh_retry_source(run: str) -> str:
    start = run.index("gh_retry() {")
    depth = 0
    for index, char in enumerate(run[start:], start):
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return run[start : index + 1]
    raise AssertionError("gh_retry() never closed")


@pytest.mark.skipif(sys.platform == "win32", reason="shells out to bash (KAN-195)")
def test_setup_gh_calls_retry_on_http_5xx(tmp_path: Path) -> None:
    import os
    import shutil

    bash = shutil.which("bash")
    if not bash:
        pytest.skip("needs bash")
    label, sweep, daily = _job_run("label"), _sweep_run(), _job_run("daily")
    body = _gh_retry_source(sweep)
    assert _gh_retry_source(label) == body
    assert _gh_retry_source(daily) == body
    assert sweep.index("# --- end of the pause check ---") < sweep.index("gh_retry() {")
    assert sweep.index("gh_retry() {") < sweep.index("gh_retry gh pr list") < sweep.index("while read -r n")
    assert "gh_retry" not in sweep[: sweep.index("# --- end of the pause check ---")]
    assert "gh_retry" not in sweep.split("while read -r n", 1)[1]
    text = WORKFLOW.read_text(encoding="utf-8")
    assert text.count("gh_retry gh label create") == 5
    assert text.count("gh_retry gh pr list") == 3
    assert text.count("gh_retry gh api") == 2
    pause = sweep.split("pause_state() {", 1)[1].split("# --- end of the pause check ---", 1)[0]
    assert "gh_retry" not in pause
    assert 'gh_retry gh api --paginate "repos/$REPO/issues?state=open' not in daily
    assert "|| rm -f" in daily and "|| pause=paused" in daily

    def run_attempts(attempts: list[tuple[int, str, str]]) -> tuple[subprocess.CompletedProcess[str], list[str]]:
        work = tmp_path / ("case-%d" % len(list(tmp_path.iterdir())))
        work.mkdir()
        attempts_dir = work / "attempts"
        attempts_dir.mkdir()
        for number, (code, out, err) in enumerate(attempts, start=1):
            slot = attempts_dir / str(number)
            slot.mkdir()
            (slot / "code").write_text(str(code), encoding="utf-8")
            (slot / "out").write_text(out, encoding="utf-8")
            (slot / "err").write_text(err, encoding="utf-8")
        fakebin = work / "bin"
        fakebin.mkdir()
        log = work / "gh.log"
        fake = fakebin / "gh"
        fake.write_text(
            "#!/bin/sh\n"
            'echo "$@" >> "$FAKE_GH_LOG"\n'
            'i=$(grep -c . "$FAKE_GH_LOG")\n'
            'slot="$FAKE_GH_DIR/$i"\n'
            'cat "$slot/out"\n'
            'cat "$slot/err" >&2\n'
            'exit "$(cat "$slot/code")"\n',
            encoding="utf-8",
        )
        fake.chmod(0o755)
        script = work / "retry.sh"
        script.write_text("set -euo pipefail\n" + body + "\ngh_retry gh pr list --label low-risk\n", encoding="utf-8")
        env = {
            "PATH": os.pathsep.join([str(fakebin), "/usr/bin", "/bin"]),
            "RUNNER_TEMP": str(work),
            "GH_RETRY_DELAY": "0",
            "FAKE_GH_LOG": str(log),
            "FAKE_GH_DIR": str(attempts_dir),
        }
        done = subprocess.run([bash, str(script)], env=env, capture_output=True, text=True, check=False)
        calls = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
        return done, calls

    retried, calls = run_attempts([(1, "partial", "HTTP 504: Gateway Timeout\n"), (0, "7\n", "")])
    assert retried.returncode == 0, retried.stderr
    assert retried.stdout == "7\n"
    assert calls == ["pr list --label low-risk", "pr list --label low-risk"]

    refused, calls = run_attempts([(1, "nope", "HTTP 422: Validation Failed\n")])
    assert refused.returncode != 0
    assert refused.stdout == ""
    assert calls == ["pr list --label low-risk"]

    exhausted, calls = run_attempts([(1, "", "HTTP 503: unavailable\n")] * 3)
    assert exhausted.returncode != 0
    assert len(calls) == 3

    server, calls = run_attempts([(1, "partial", "HTTP 500: boom\n"), (0, "ok\n", "")])
    assert server.returncode == 0, server.stderr
    assert server.stdout == "ok\n"
    assert len(calls) == 2


START_CI = 'gh workflow run ci.yml --repo "$REPO" --ref main'


def test_sweep_reports_a_merge_and_a_separate_job_starts_ci_on_main() -> None:
    jobs = _wf()["jobs"]
    sweep, start = jobs["sweep"], jobs["start-main-ci"]
    run = _sweep_run()
    step = next(s for s in sweep["steps"] if "run" in s)
    assert sweep["outputs"]["merged"] == "${{ steps.%s.outputs.merged }}" % step["id"]
    assert "gh workflow run" not in run
    assert run.index("merged=0") < run.index('updated=""') < run.index("trap ") < run.index("pr_gate.py paused") < run.index("while read -r n")
    assert """trap 'echo "merged=$merged" >> "$GITHUB_OUTPUT"; echo "updated=$updated" >> "$GITHUB_OUTPUT"' EXIT""" in run
    assert run.count("merged=0") == 1
    # KAN-697: the late-merge loop sets merged=1 too, before the open PRs; this is the one in their own loop.
    late = run.index('done < "$work/late"')
    assert run.index("gh pr merge") < run.index("merged=1", late) < run.index('done < "$work/prs"')
    assert "${{" not in run
    assert start["permissions"] == {"actions": "write", "contents": "read"}
    assert start["needs"] == "sweep"
    assert "needs.sweep.outputs.merged == '1'" in start["if"]
    assert start["runs-on"] == "ubuntu-latest" and start["timeout-minutes"] == 5
    assert len(start["steps"]) == 1 and start["steps"][0]["run"].count(START_CI) == 1
    assert not any("uses" in x for x in start["steps"])
    assert "${{" not in start["steps"][0]["run"]


FAKE_SWEEP_GH = """#!/bin/sh
echo "$@" >> "$FAKE_GH_LOG"
case "$*" in
  "pr list"*"--label low-risk"*) echo 5; echo 6 ;;
  "api repos/o/r/pulls/"[56]) echo '{"head":{"sha":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}}' ;;
  "api"*"issues?state=open"*)
    # FAKE_PAUSE_AFTER_MERGE: the pause label appears once a PR has been merged.
    if [ -n "$FAKE_PAUSE_AFTER_MERGE" ] && grep -q "^pr merge" "$FAKE_GH_LOG"; then
      echo '[{"number":1,"state":"open","labels":[{"name":"auto-work-paused"}]}]'
    else
      echo '[]'
    fi ;;
  "api"*"/comments"*) echo '[]' ;;
  "api"*"/files"*) echo '[]' ;;
  "api"*"/status") echo '{}' ;;
esac
exit 0
"""

# merge-ready answers from FAKE_VERDICT; every other pr_gate.py command (paused) runs for real.
FAKE_SWEEP_PY = """#!/bin/sh
if [ "$2" = merge-ready ]; then echo "$FAKE_VERDICT"; exit 0; fi
if [ "$2" = delete-branch ] && [ -n "$FAKE_DELETE_BRANCH_CRASH" ]; then exit 1; fi
exec "$REAL_PYTHON" "$@"
"""


@pytest.mark.skipif(sys.platform != "linux", reason="the sweep runs only on Ubuntu; needs GNU timeout and grep on PATH")
@pytest.mark.parametrize(
    ("verdict", "pause_after_merge", "merged"),
    [("ready", False, 1), ("not-ready", False, 0), ("ready", True, 1)],
)
def test_sweep_reports_merged_in_github_output(tmp_path: Path, verdict: str, pause_after_merge: bool, merged: int) -> None:
    import os
    import shutil
    import subprocess

    bash, jq = shutil.which("bash"), shutil.which("jq")
    if not bash or not jq:
        pytest.skip("needs bash and jq")
    script = tmp_path / "sweep.sh"
    script.write_text(_sweep_run(), encoding="utf-8")
    fakebin = tmp_path / "bin"
    fakebin.mkdir()
    for name, body in (("gh", FAKE_SWEEP_GH), ("python3", FAKE_SWEEP_PY)):
        f = fakebin / name
        f.write_text(body, encoding="utf-8")
        f.chmod(0o755)
    log = tmp_path / "gh.log"
    out = tmp_path / "github_output"
    env = {
        "PATH": os.pathsep.join([str(fakebin), str(Path(jq).parent), str(Path(bash).parent)]),
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_OUTPUT": str(out),
        "REPO": "o/r",
        "AUTO_MERGE": "on",
        "FAKE_VERDICT": verdict,
        "FAKE_GH_LOG": str(log),
        "REAL_PYTHON": sys.executable,
        "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
    }
    if pause_after_merge:
        env["FAKE_PAUSE_AFTER_MERGE"] = "1"
    done = subprocess.run([bash, str(script)], cwd=ROOT, env=env, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    calls = log.read_text(encoding="utf-8").splitlines()
    assert not any(c.startswith("workflow run") for c in calls)  # the sweep holds no actions: write
    assert out.read_text(encoding="utf-8").splitlines() == [f"merged={merged}", "updated="]
    if pause_after_merge:
        assert "Auto-work is paused" in done.stdout  # the second PR hit the pause and the script left early
        assert sum(c.startswith("pr merge") for c in calls) == 1


PULL_PATH = "repos/o/r/pulls/7"
REF_PATH = "repos/o/r/git/ref/heads/feat%2Fa%2Fb"
HEAD_PULLS = "repos/o/r/pulls?state=open&per_page=100&head=o:feat%2Fa%2Fb"
BASE_PULLS = "repos/o/r/pulls?state=open&per_page=100&base=feat%2Fa%2Fb"
DELETE_ARGS = ["api", "--method", "DELETE", "repos/o/r/git/refs/heads/feat%2Fa%2Fb"]


def _merged_pr(ref: str = "feat/a/b", head_repo: str = "o/r", **head: Any) -> dict[str, Any]:
    return _pr(
        head={"sha": HEAD, "ref": ref, "repo": {"full_name": head_repo}, **head},
        base={"ref": "release", "repo": {"full_name": "o/r", "default_branch": "trunk"}},
    )


def _ref(sha: str = HEAD, ref: str = "refs/heads/feat/a/b") -> dict[str, Any]:
    return {"ref": ref, "object": {"sha": sha}}


def _pull_now(ref: str = "feat/a/b", sha: str = HEAD, **over: Any) -> dict[str, Any]:
    return {"number": 7, "merged": True, "head": {"ref": ref, "sha": sha}, **over}


def _fake_branch_gh(
    monkeypatch: pytest.MonkeyPatch, pr: dict[str, Any] | None = None, delete_rc: int | None = 0, **answers: Any
) -> list[list[str]]:
    """Fake the one ``gh`` runner, and ``time.sleep`` (each wait is recorded as a ``["sleep", seconds]`` call).

    The replies are built from ``pr``'s own repository, branch, sha and number, so only the check under test can keep
    the branch. ``answers`` overrides ``pull``, ``ref``, ``head`` and ``base`` (None is a failed call). A list of
    ``pulls`` answers the pull request reads one by one. ``delete_rc`` None means ``gh`` did not run.
    """
    import subprocess

    pr = _merged_pr() if pr is None else pr
    head, base = pr.get("head") or {}, pr.get("base") or {}
    base_repo = base.get("repo")
    repo = (base_repo.get("full_name") if isinstance(base_repo, dict) else None) or "o/r"
    branch, sha, number = head.get("ref", "feat/a/b"), head.get("sha", HEAD), pr.get("number")
    enc = quote(str(branch), safe="")
    owner = quote(repo.split("/")[0], safe="")
    pull = answers.get("pull", {"number": number, "merged": True, "head": {"ref": branch, "sha": sha}})
    pulls = list(answers.get("pulls", []))
    replies = {
        f"repos/{repo}/git/ref/heads/{enc}": answers.get("ref", _ref(sha=sha, ref=f"refs/heads/{branch}")),
        f"repos/{repo}/pulls?state=open&per_page=100&head={owner}:{enc}": answers.get("head", []),
        f"repos/{repo}/pulls?state=open&per_page=100&base={enc}": answers.get("base", []),
    }
    calls: list[list[str]] = []

    def run(args: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[bytes] | None:
        calls.append(args)
        if "DELETE" in args:
            return None if delete_rc is None else subprocess.CompletedProcess(args, delete_rc, b"", b"")
        if args[-1] == f"repos/{repo}/pulls/{number}":
            reply = pulls.pop(0) if pulls else pull
        else:
            reply = replies.get(args[-1])
        return subprocess.CompletedProcess(args, 1 if reply is None else 0, json.dumps(reply).encode(), b"")

    monkeypatch.setattr(gate.gate_common, "run_gh", run)
    monkeypatch.setattr(gate.time, "sleep", lambda seconds: calls.append(["sleep", str(seconds)]))
    return calls


def test_a_merged_branch_is_deleted_by_its_encoded_name(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _fake_branch_gh(monkeypatch)
    assert gate.delete_merged_branch(_merged_pr()) == 'Branch "feat/a/b" deleted.'
    assert calls == [["api", PULL_PATH], ["api", REF_PATH], ["api", HEAD_PULLS], ["api", BASE_PULLS], DELETE_ARGS]


def test_the_merged_pr_still_listed_as_open_does_not_block(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _fake_branch_gh(monkeypatch, head=[{"number": 7}])
    gate.delete_merged_branch(_merged_pr())
    assert calls[-1] == DELETE_ARGS


@pytest.mark.parametrize("late", [[_pull_now(merged=False)], [None, _pull_now(merged=False)]])
def test_a_merge_github_does_not_show_yet_is_read_again(
    monkeypatch: pytest.MonkeyPatch, late: list[dict[str, Any] | None]
) -> None:
    calls = _fake_branch_gh(monkeypatch, pulls=late)
    assert gate.delete_merged_branch(_merged_pr()) == 'Branch "feat/a/b" deleted.'
    reads = [["api", PULL_PATH], ["sleep", "2"]] * len(late) + [["api", PULL_PATH]]
    assert calls == [*reads, ["api", REF_PATH], ["api", HEAD_PULLS], ["api", BASE_PULLS], DELETE_ARGS]


@pytest.mark.parametrize("pull", [_pull_now(merged=False, state="open"), None])
def test_the_merge_is_read_three_times_and_no_more(
    monkeypatch: pytest.MonkeyPatch, pull: dict[str, Any] | None
) -> None:
    calls = _fake_branch_gh(monkeypatch, pull=pull)
    assert gate.delete_merged_branch(_merged_pr()) == 'Branch "feat/a/b" kept: GitHub does not show the pull request as merged.'
    read, wait = ["api", PULL_PATH], ["sleep", "2"]
    assert calls == [read, wait, read, wait, read]


NO_HEAD = "Branch kept: the pull request data has no head or base."
FORK = "Branch kept: the pull request is from a fork, or its repository is unknown."
BAD_REPO = "Branch kept: the repository name is unreadable."
NO_REF = "Branch kept: the head branch or sha is missing."
PROTECTED = "kept: it is the main, default or base branch."
NO_NUMBER = "kept: the pull request number is missing."
NOT_MERGED = "kept: GitHub does not show the pull request as merged."
NO_BRANCH = "not found or unreadable, nothing deleted."
MOVED = "kept: it moved after the merge."
NO_LIST = "kept: the open pull requests could not be read."
IN_USE = "kept: another open pull request uses it."


def _bad_repo_pr() -> dict[str, Any]:
    repo = {"full_name": "o/r/extra", "default_branch": "trunk"}
    return _pr(head={"sha": HEAD, "ref": "feat/a/b", "repo": repo}, base={"ref": "release", "repo": repo})


# Each of these is refused before GitHub is asked anything.
@pytest.mark.parametrize(
    ("pr", "reason"),
    [
        (_pr(head=None), NO_HEAD),
        (_pr(base=None), NO_HEAD),
        (_merged_pr(head_repo="someone/r"), FORK),
        (_pr(head={"sha": HEAD, "ref": "feat/a/b", "repo": None}), FORK),
        # A repository that is not an object, on either side.
        (_pr(head={"sha": HEAD, "ref": "feat/a/b", "repo": "o/r"}), FORK),
        (_pr(base={"ref": "release", "repo": None}), FORK),
        (_pr(base={"ref": "release", "repo": "o/r"}), FORK),
        (_bad_repo_pr(), BAD_REPO),
        (_merged_pr(ref=""), NO_REF),
        (_merged_pr(sha="abc"), NO_REF),
        (_merged_pr(sha=None), NO_REF),
        (_merged_pr(sha=5), NO_REF),
        # One row for each of the three names: the branch matches only that one.
        (_merged_pr(ref="main"), PROTECTED),
        (_merged_pr(ref="trunk"), PROTECTED),
        (_merged_pr(ref="release"), PROTECTED),
        ({**_merged_pr(), "number": None}, NO_NUMBER),
        ({**_merged_pr(), "number": 0}, NO_NUMBER),
    ],
)
def test_a_branch_that_may_still_be_needed_is_kept(
    monkeypatch: pytest.MonkeyPatch, pr: dict[str, Any], reason: str
) -> None:
    calls = _fake_branch_gh(monkeypatch, pr)
    said = gate.delete_merged_branch(pr)
    assert said.endswith(reason), said
    assert calls == []


@pytest.mark.parametrize(
    ("answers", "reason"),
    [
        ({"pull": _pull_now(merged=False, state="open")}, NOT_MERGED),
        ({"pull": None}, NOT_MERGED),
        ({"pull": {"number": 7, "head": {"ref": "feat/a/b", "sha": HEAD}}}, NOT_MERGED),
        ({"pull": _pull_now(merged="true")}, NOT_MERGED),
        ({"pull": _pull_now(number=8)}, NOT_MERGED),
        ({"pull": _pull_now(head=None)}, NOT_MERGED),
        ({"pull": _pull_now(ref="feat/other")}, NOT_MERGED),
        ({"pull": _pull_now(sha="b" * 40)}, NOT_MERGED),
        ({"ref": None}, NO_BRANCH),
        ({"ref": _ref(ref="refs/heads/feat/a/bc")}, NO_BRANCH),
        ({"ref": {"ref": "refs/heads/feat/a/b"}}, NO_BRANCH),
        ({"ref": {"ref": "refs/heads/feat/a/b", "object": {"sha": ""}}}, NO_BRANCH),
        ({"ref": _ref(sha="b" * 40)}, MOVED),
        ({"head": None}, NO_LIST),
        ({"base": None}, NO_LIST),
        ({"base": {"message": "Not Found"}}, NO_LIST),
        ({"head": ["x"]}, NO_LIST),
        ({"head": [{"number": 7}, {"number": 8}]}, IN_USE),
        ({"base": [{"number": 9}]}, IN_USE),
    ],
)
def test_a_branch_is_kept_when_what_github_says_does_not_allow_the_delete(
    monkeypatch: pytest.MonkeyPatch, answers: dict[str, Any], reason: str
) -> None:
    calls = _fake_branch_gh(monkeypatch, **answers)
    assert gate.delete_merged_branch(_merged_pr()) == f'Branch "feat/a/b" {reason}'
    assert not any("DELETE" in c for c in calls)


@pytest.mark.parametrize("delete_rc", [1, None])
def test_a_delete_that_fails_is_a_workflow_warning(monkeypatch: pytest.MonkeyPatch, delete_rc: int | None) -> None:
    pr = _merged_pr(ref="x\n::error::y")
    _fake_branch_gh(monkeypatch, pr, delete_rc=delete_rc)
    said = gate.delete_merged_branch(pr)
    assert said == '::warning::Branch "x\\n::error::y" may not have been deleted: the delete call failed.'
    assert "\n" not in said


def test_a_percent_in_a_branch_name_is_not_decoded_in_the_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    pr = _merged_pr(ref="x%0A::error::x")
    _fake_branch_gh(monkeypatch, pr, delete_rc=1)
    said = gate.delete_merged_branch(pr)
    assert said == '::warning::Branch "x%250A::error::x" may not have been deleted: the delete call failed.'


def test_a_branch_name_cannot_write_a_workflow_command(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_branch_gh(monkeypatch)
    said = gate.delete_merged_branch(_merged_pr(ref="##[error]x\n::error::y"))
    assert said.startswith("Branch ") and "\n" not in said and "##[" not in said


def test_delete_branch_returns_0_when_the_delete_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _fake_branch_gh(monkeypatch, delete_rc=1)
    path = tmp_path / "pr.json"
    path.write_text(json.dumps(_merged_pr()), encoding="utf-8")
    assert gate.main(["delete-branch", "--pr", str(path)]) == 0
    assert capsys.readouterr().out.startswith('::warning::Branch "feat/a/b" may not have been deleted')


@pytest.mark.parametrize("content", [None, "not json", "[1]", '{"head": "x", "base": 1}'])
def test_delete_branch_returns_0_for_an_unreadable_pr_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], content: str | None
) -> None:
    calls = _fake_branch_gh(monkeypatch)
    path = tmp_path / "pr.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    assert gate.main(["delete-branch", "--pr", str(path)]) == 0
    assert capsys.readouterr().out.startswith("Branch kept")
    assert calls == []


FAKE_DELETE_GH = """#!/bin/sh
echo "$@" >> "$FAKE_GH_LOG"
pr() {
  merged=false
  by=null
  sha=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
  if grep -q "^pr merge $1 " "$FAKE_GH_LOG"; then
    # A failed merge reads as not merged, unless FAKE_MERGE_LANDED names the first read that shows it.
    reads=$(sed -n "/^pr merge $1 /,\\$p" "$FAKE_GH_LOG" | grep -c "^api repos/o/r/pulls/$1\\$")
    [ "$FAKE_AFTER_MERGE_READ" = error ] && exit 1
    [ "$FAKE_AFTER_MERGE_READ" = not-json ] && { echo "<html>"; exit 0; }
    [ "$FAKE_AFTER_MERGE_READ" = empty ] && exit 0
    if [ "${FAKE_MERGE_RC:-0}" = 0 ] || { [ -n "$FAKE_MERGE_LANDED" ] && [ "$reads" -ge "$FAKE_MERGE_LANDED" ]; }; then
      merged=true
      by='{"login":"'"${FAKE_MERGED_BY:-github-actions[bot]}"'"}'
      sha=${FAKE_MERGED_SHA:-$sha}
    fi
  fi
  printf '{"number":%s,"merged":%s,"merged_by":%s,"head":{"sha":"%s","ref":"feat/x%s","repo":{"full_name":"o/r"}},' "$1" "$merged" "$by" "$sha" "$1"
  printf '"base":{"ref":"main","sha":"cccccccccccccccccccccccccccccccccccccccc","repo":{"full_name":"o/r","default_branch":"main"}},'
  printf '"labels":%s,"mergeable_state":"%s"}\n' "${FAKE_LABELS:-[]}" "${FAKE_STATE:-clean}"
}
# The head after update-branch: the new one from read number FAKE_NEW_HEAD_AT on, the old one before it.
head_sha() {
  reads=$(grep -c "^api repos/o/r/pulls/$1 --jq .head.sha\\$" "$FAKE_GH_LOG")
  if [ -n "$FAKE_NEW_HEAD_AT" ] && [ "$reads" -ge "$FAKE_NEW_HEAD_AT" ]; then
    echo dddddddddddddddddddddddddddddddddddddddd
  else
    echo aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
  fi
}
case "$*" in
  "pr list"*"--label low-risk"*) echo 5; echo 6 ;;
  "pr merge"*) exit "${FAKE_MERGE_RC:-0}" ;;
  "api --method DELETE"*) exit "${FAKE_DELETE_RC:-0}" ;;
  "api --method PUT"*) [ -z "$FAKE_PUT_ERR" ] || { echo "$FAKE_PUT_ERR" >&2; exit 1; } ;;
  "pr comment"*) exit "${FAKE_COMMENT_RC:-0}" ;;
  "api repos/o/r/pulls/5 --jq .head.sha") head_sha 5 ;;
  "api repos/o/r/pulls/6 --jq .head.sha") head_sha 6 ;;
  "api repos/o/r/pulls/5") pr 5 ;;
  "api repos/o/r/pulls/6") pr 6 ;;
  "api repos/o/r/git/ref/heads/feat%2Fx"*)
    n=${2##*x}
    printf '{"ref":"refs/heads/feat/x%s","object":{"sha":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}}\n' "$n" ;;
  "api repos/o/r/pulls?state=open"*) echo '[]' ;;
  "api repos/o/r/pulls?state=closed"*)
    [ -z "$FAKE_CLOSED_RC" ] || exit "$FAKE_CLOSED_RC"
    if [ -n "$FAKE_LATE_DIR" ]; then cat "$FAKE_LATE_DIR/closed.json"; else echo '[]'; fi ;;
  "api repos/o/r/pulls/"[0-9][0-9]) cat "$FAKE_LATE_DIR/${2##*/}.json" ;;
  "api"*"issues?state=open"*) echo "${FAKE_PAUSE:-[]}" ;;
  "api"*"/comments"*) echo "${FAKE_COMMENTS:-[]}" ;;
  "api"*"/files"*) echo '[]' ;;
  "api"*"/status") echo '{}' ;;
esac
exit 0
"""


# Records the time limit and the command it wraps; FAKE_TIMEOUT_CUT makes it act like a call that was cut off.
FAKE_TIMEOUT = """#!/bin/sh
echo "$1 $4" >> "$FAKE_TIMEOUT_LOG"
[ -n "$FAKE_TIMEOUT_CUT" ] && exit 124
shift
exec "$@"
"""


@pytest.mark.skipif(sys.platform != "linux", reason="the sweep runs only on Ubuntu; needs GNU timeout and grep on PATH")
@pytest.mark.parametrize(
    ("verdict", "merge_rc", "delete_rc", "failure", "deletes", "merged"),
    [
        ("ready", 0, 0, "", 2, 1),
        ("ready", 0, 1, "", 2, 1),
        ("ready", 0, 0, "crash", 0, 1),
        ("ready", 0, 0, "cut-off", 0, 1),
        ("not-ready", 0, 0, "", 0, 0),
        ("ready", 1, 0, "", 0, 0),
    ],
)
def test_sweep_deletes_the_branch_only_after_a_merge(
    tmp_path: Path, verdict: str, merge_rc: int, delete_rc: int, failure: str, deletes: int, merged: int
) -> None:
    done, calls, out = _run_delete_sweep(
        tmp_path,
        FAKE_VERDICT=verdict,
        FAKE_MERGE_RC=str(merge_rc),
        FAKE_DELETE_RC=str(delete_rc),
        FAKE_DELETE_BRANCH_CRASH="1" if failure == "crash" else "",
        FAKE_TIMEOUT_CUT="1" if failure == "cut-off" else "",
    )
    deleted = [i for i, c in enumerate(calls) if c.startswith("api --method DELETE")]
    assert [calls[i] for i in deleted] == [f"api --method DELETE repos/o/r/git/refs/heads/feat%2Fx{n}" for n in (5, 6)][:deletes]
    merges = [i for i, c in enumerate(calls) if c.startswith("pr merge")]
    assert len(merges) == (2 if verdict == "ready" else 0)  # a failed delete or merge does not stop the next PR
    if deletes:
        assert merges[0] < deleted[0] < merges[1] < deleted[1]
    for n in (5, 6):
        assert (f"::warning::PR {n}: merged, but its branch may not have been deleted" in done.stdout) == bool(failure)
    limits = tmp_path / "timeout.log"
    # Every delete, and nothing else, runs under the 60 s limit.
    assert (limits.read_text(encoding="utf-8").splitlines() if limits.exists() else []) == (
        ["60 delete-branch"] * 2 if merged else []
    )
    assert out == [f"merged={merged}", "updated="]


# KAN-445: what the gate does when `gh pr merge` fails, by what the PR reads after it.
@pytest.mark.skipif(sys.platform != "linux", reason="the sweep runs only on Ubuntu; needs GNU timeout and grep on PATH")
@pytest.mark.parametrize(
    ("fakes", "reads", "result"),
    [
        ({"FAKE_MERGE_LANDED": "1"}, 1, "merged"),
        ({"FAKE_MERGE_LANDED": "2"}, 2, "merged"),
        ({"FAKE_AFTER_MERGE_READ": "error"}, 3, "unknown"),
        ({"FAKE_AFTER_MERGE_READ": "not-json"}, 3, "unknown"),
        ({"FAKE_AFTER_MERGE_READ": "empty"}, 3, "unknown"),
        ({}, 3, "refused"),
        ({"FAKE_MERGE_LANDED": "1", "FAKE_MERGED_SHA": "b" * 40}, 3, "refused"),
        ({"FAKE_MERGE_LANDED": "1", "FAKE_MERGED_BY": "someone"}, 3, "refused"),
    ],
)
def test_sweep_looks_before_it_calls_a_failed_merge_refused(
    tmp_path: Path, fakes: dict[str, str], reads: int, result: str
) -> None:
    done, calls, out = _run_delete_sweep(tmp_path, FAKE_VERDICT="ready", FAKE_MERGE_RC="1", **fakes)
    assert [c.split()[2] for c in calls if c.startswith("pr merge")] == ["5", "6"]  # never sent again
    assert out == [f"merged={0 if result == 'refused' else 1}", "updated="]
    sleeps = tmp_path / "sleep.log"
    assert (sleeps.read_text(encoding="utf-8").splitlines() if sleeps.exists() else []) == ["5"] * (reads - 1) * 2
    for n in (5, 6):
        after = calls[next(i for i, c in enumerate(calls) if c.startswith(f"pr merge {n} ")) + 1 :]
        looks = after[: next((i for i, c in enumerate(after) if not c == f"api repos/o/r/pulls/{n}"), len(after))]
        assert len(looks) == reads
        assert (f"PR {n}: the merge reply was lost, but GitHub shows the gate merged it" in done.stdout) == (result == "merged")
        assert (f"::warning::PR {n}: unknown whether the PR merged" in done.stdout) == (result == "unknown")
        assert (f"::warning::PR {n}: merge refused" in done.stdout) == (result == "refused")
        assert (f"pr edit {n} --repo o/r --add-label auto-merged" in calls) == (result == "merged")
        assert (f"api --method DELETE repos/o/r/git/refs/heads/feat%2Fx{n}" in calls) == (result == "merged")


def _closed_prs(tmp_path: Path) -> str:
    """Closed PRs 11 to 16 for the fake ``gh``; only 11 is a late merge by the gate that still needs finishing."""
    now = datetime.now(timezone.utc)
    rows = [
        (11, 1, "low-risk", "github-actions[bot]", []),
        (12, 1, "risky", "someone", []),
        (13, 1, "low-risk", "github-actions[bot]", ["auto-merged"]),
        (14, 1, "needs-vickey", "github-actions[bot]", []),
        (15, 4, "risky", "github-actions[bot]", []),
        (16, None, "risky", "", []),  # closed, never merged
    ]
    folder = tmp_path / "late"
    folder.mkdir()
    listed = []
    for number, days, label, by, more in rows:
        pr = {
            "number": number,
            "merged": days is not None,
            "merged_at": None if days is None else (now - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "merged_by": {"login": by} if by else None,
            "labels": [{"name": name} for name in [label, *more]],
            "head": {"sha": "a" * 40, "ref": f"feat/x{number}", "repo": {"full_name": "o/r"}},
            "base": {"ref": "main", "sha": "c" * 40, "repo": {"full_name": "o/r", "default_branch": "main"}},
        }
        (folder / f"{number}.json").write_text(json.dumps(pr), encoding="utf-8")
        listed.append(pr)
    (folder / "closed.json").write_text(json.dumps(listed), encoding="utf-8")
    return str(folder)


# KAN-697: GitHub can show a merge only after the sweep that sent it stopped looking.
@pytest.mark.skipif(sys.platform != "linux", reason="the sweep runs only on Ubuntu; needs GNU timeout and grep on PATH")
def test_a_later_sweep_finishes_a_merge_that_github_showed_late(tmp_path: Path) -> None:
    done, calls, out = _run_delete_sweep(
        tmp_path, FAKE_VERDICT="not-ready", FAKE_LATE_DIR=_closed_prs(tmp_path)
    )
    changes = [c for c in calls if c.startswith(("pr merge", "pr edit", "pr comment", "api --method"))]
    assert changes == [
        "api --method DELETE repos/o/r/git/refs/heads/feat%2Fx11",
        "pr edit 11 --repo o/r --add-label auto-merged",  # last, so a cut-off sweep is finished by the next one
    ]
    assert "PR 11: finished an earlier merge" in done.stdout
    assert (tmp_path / "timeout.log").read_text(encoding="utf-8").splitlines() == ["60 delete-branch"]
    assert out == ["merged=1", "updated="]


@pytest.mark.skipif(sys.platform != "linux", reason="the sweep runs only on Ubuntu; needs GNU timeout and grep on PATH")
def test_a_closed_list_that_cannot_be_read_warns_and_the_open_prs_are_still_handled(tmp_path: Path) -> None:
    done, calls, out = _run_delete_sweep(tmp_path, FAKE_VERDICT="ready", FAKE_CLOSED_RC="1")
    assert "::warning::could not read the closed PRs" in done.stdout
    assert [c.split()[2] for c in calls if c.startswith("pr merge")] == ["5", "6"]
    assert out == ["merged=1", "updated="]


@pytest.mark.skipif(sys.platform != "linux", reason="the sweep runs only on Ubuntu; needs GNU timeout and grep on PATH")
def test_a_late_merge_that_cannot_be_read_warns_and_the_sweep_goes_on(tmp_path: Path) -> None:
    folder = _closed_prs(tmp_path)
    (Path(folder) / "11.json").write_text("<html>", encoding="utf-8")
    done, calls, out = _run_delete_sweep(tmp_path, FAKE_VERDICT="not-ready", FAKE_LATE_DIR=folder)
    assert "::warning::PR 11: could not read the closed PR" in done.stdout
    assert not any(c.startswith(("pr edit 11 ", "api --method DELETE")) for c in calls)
    assert "api repos/o/r/pulls/6" in calls
    assert out == ["merged=0", "updated="]


@pytest.mark.skipif(sys.platform != "linux", reason="the sweep runs only on Ubuntu; needs GNU timeout and grep on PATH")
def test_a_paused_sweep_finishes_no_late_merge(tmp_path: Path) -> None:
    pause = json.dumps([{"number": 1, "state": "open", "labels": [{"name": "auto-work-paused"}]}])
    done, calls, out = _run_delete_sweep(
        tmp_path, FAKE_VERDICT="ready", FAKE_LATE_DIR=_closed_prs(tmp_path), FAKE_PAUSE=pause
    )
    assert "Auto-work is paused" in done.stdout
    assert len(calls) == 1 and "issues?state=open" in calls[0]
    assert out == ["merged=0", "updated="]


def _run_delete_sweep(tmp_path: Path, **fakes: str) -> tuple[Any, list[str], list[str]]:
    """Run the real sweep script over two PRs with a fake ``gh``; return the run, its calls and its outputs."""
    import os
    import shutil
    import subprocess

    bash, jq = shutil.which("bash"), shutil.which("jq")
    if not bash or not jq:
        pytest.skip("needs bash and jq")
    script = tmp_path / "sweep.sh"
    script.write_text(_sweep_run(), encoding="utf-8")
    fakebin = tmp_path / "bin"
    fakebin.mkdir()
    fake_sleep = '#!/bin/sh\necho "$@" >> "$FAKE_SLEEP_LOG"\n'  # records the wait and does not wait
    for name, body in (("gh", FAKE_DELETE_GH), ("python3", FAKE_SWEEP_PY), ("timeout", FAKE_TIMEOUT), ("sleep", fake_sleep)):
        f = fakebin / name
        f.write_text(body, encoding="utf-8")
        f.chmod(0o755)
    log = tmp_path / "gh.log"
    out = tmp_path / "github_output"
    env = {
        "PATH": os.pathsep.join([str(fakebin), str(Path(jq).parent), str(Path(bash).parent)]),
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_OUTPUT": str(out),
        "REPO": "o/r",
        "AUTO_MERGE": "on",
        "FAKE_TIMEOUT_LOG": str(tmp_path / "timeout.log"),
        "FAKE_SLEEP_LOG": str(tmp_path / "sleep.log"),
        "FAKE_GH_LOG": str(log),
        "REAL_PYTHON": sys.executable,
        "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
        **fakes,
    }
    done = subprocess.run([bash, str(script)], cwd=ROOT, env=env, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    calls = log.read_text(encoding="utf-8").splitlines()
    return done, calls, out.read_text(encoding="utf-8").splitlines()


# KAN-678: a reply to update-branch can be lost after GitHub took the request.
@pytest.mark.skipif(sys.platform != "linux", reason="the sweep runs only on Ubuntu; needs GNU timeout and grep on PATH")
@pytest.mark.parametrize(
    ("error", "head_at", "reads", "warning"),
    [
        ("gh: Server Error (HTTP 502)", 1, 1, ""),
        ("gh: Server Error (HTTP 502)", 2, 2, ""),
        ('Put "https://api.github.com/x": EOF', 2, 2, ""),
        ("gh: Server Error (HTTP 502)", 0, 24, "update-branch got no answer and the new head did not appear within 120s"),
        ("gh: expected head sha didn't match (HTTP 422)", 0, 1, "update-branch failed and the head did not move"),
    ],
)
def test_sweep_waits_for_the_new_head_when_the_update_branch_reply_is_lost(
    tmp_path: Path, error: str, head_at: int, reads: int, warning: str
) -> None:
    done, calls, out = _run_delete_sweep(
        tmp_path, FAKE_STATE="behind", FAKE_PUT_ERR=error, FAKE_NEW_HEAD_AT=str(head_at or "")
    )
    refused = "HTTP 422" in error
    assert [c.split()[3] for c in calls if c.startswith("api --method PUT")] == [
        f"repos/o/r/pulls/{n}/update-branch" for n in (5, 6)
    ]  # never sent again
    sleeps = tmp_path / "sleep.log"
    waited = sleeps.read_text(encoding="utf-8").splitlines() if sleeps.exists() else []
    assert waited == ([] if refused else ["5"] * reads * 2)
    updated = " ".join(f"{n}:{'d' * 40}:{'c' * 40}:feat/x{n}" for n in (5, 6)) if head_at else ""
    assert out == ["merged=0", f"updated={updated}"]
    assert error in done.stderr  # what gh said is still printed
    for n in (5, 6):
        assert calls.count(f"api repos/o/r/pulls/{n} --jq .head.sha") == reads
        assert any(c.startswith(f"pr comment {n} ") for c in calls) == bool(head_at)
        if warning:
            assert f"::warning::PR {n}: {warning}" in done.stdout


def _trial_note(sha: str = HEAD) -> str:
    body = f"<!-- operon-gate-trial: {sha} -->"
    return json.dumps([{"user": {"login": "github-actions[bot]"}, "body": body}])


def _trial_sweep(tmp_path: Path, **fakes: str) -> tuple[list[str], list[str]]:
    """One trial-mode sweep; return the PRs that got a note and the PRs that got the label."""
    tmp_path.mkdir(exist_ok=True)
    _, calls, _ = _run_delete_sweep(tmp_path, **{"FAKE_VERDICT": "ready", "AUTO_MERGE": "", **fakes})
    assert not any(c.startswith("pr merge") for c in calls)
    noted = [c.split()[2] for c in calls if c.startswith("pr comment")]
    return noted, [c.split()[2] for c in calls if c.endswith("--add-label gate-would-merge")]


# KAN-678: the trial note's reply, or the label call after it, can be lost.
@pytest.mark.skipif(sys.platform != "linux", reason="the sweep runs only on Ubuntu; needs GNU timeout and grep on PATH")
def test_a_later_sweep_adds_the_would_merge_label_that_a_lost_reply_left_off(tmp_path: Path) -> None:
    labelled = '[{"name":"gate-would-merge"}]'
    # The note was posted and its reply lost: no label yet.
    assert _trial_sweep(tmp_path / "lost", FAKE_COMMENT_RC="1") == (["5", "6"], [])
    # The next sweep sees the note, does not post it again and adds the label.
    assert _trial_sweep(tmp_path / "next", FAKE_COMMENTS=_trial_note()) == ([], ["5", "6"])
    assert _trial_sweep(tmp_path / "done", FAKE_COMMENTS=_trial_note(), FAKE_LABELS=labelled) == ([], [])
    # A new head gets its note; a label already there is not added again.
    assert _trial_sweep(tmp_path / "newhead", FAKE_LABELS=labelled) == (["5", "6"], [])
    # With AUTO_MERGE on, the sweep merges and adds no trial label.
    done, calls, _ = _run_delete_sweep(tmp_path, FAKE_VERDICT="ready", FAKE_COMMENTS=_trial_note())
    assert len([c for c in calls if c.startswith("pr merge")]) == 2
    assert not any(c.endswith("--add-label gate-would-merge") for c in calls), done.stdout


# KAN-678: one dropped `gh workflow run` must not skip the other starts.
@pytest.mark.skipif(sys.platform == "win32", reason="runs the gate's bash steps")
@pytest.mark.parametrize("failing", ["ci.yml", "security.yml", "red-test.yml", ""])
def test_a_failed_start_does_not_skip_the_other_starts(tmp_path: Path, failing: str) -> None:
    import os
    import shutil

    if not shutil.which("jq") or not shutil.which("bash"):
        pytest.skip("needs bash and jq")
    fake = tmp_path / "gh"
    fake.write_text(
        '#!/bin/sh\necho "$@" >> "$FAKE_GH_LOG"\n'
        'case "$*" in\n'
        '  "workflow run $FAILING "*"feat/x5"*) echo "HTTP 502" >&2; exit 1 ;;\n'
        '  *actions/*) echo \'{"workflow_runs":[]}\' ;;\n'
        "esac\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    log = tmp_path / "gh.log"
    env = {
        **os.environ,
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        "FAKE_GH_LOG": str(log),
        "FAILING": failing or "none",
        "REPO": "o/r",
        "UPDATED": f"5:{HEAD}:{OLD}:feat/x5 6:{HEAD}:{OLD}:feat/x6",
    }
    script = _wf()["jobs"]["start-updated-checks"]["steps"][0]["run"]
    done = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, check=False)
    starts = [c for c in log.read_text(encoding="utf-8").splitlines() if c.startswith("workflow run ")]
    assert [(c.split()[2], c.split()[6]) for c in starts] == [
        (workflow, f"feat/x{n}") for n in (5, 6) for workflow in ("ci.yml", "security.yml", "red-test.yml")
    ]  # all six, each exactly once
    assert done.returncode == (1 if failing else 0), done.stderr
    warnings = [line for line in done.stdout.splitlines() if line.startswith("::warning::")]
    assert warnings == ([f"::warning::PR 5: {failing} may not have started"] if failing else [])


def test_sweep_checks_the_pause_again_before_each_merge_and_note() -> None:
    loop = _sweep_run().split("while read -r n", 1)[1]
    again = loop.index('"$(pause_state)"')
    assert again < loop.index("gh pr merge") and again < loop.index("gh pr comment")
    # The no-real-check note re-checks the pause before commenting, and the ready path before the merge.
    # A behind branch also re-checks before it updates (see test_sweep_updates_a_behind_branch_once_per_head_and_does_not_merge_it).
    note = loop.split('[ "$verdict" = no-real-check ]', 1)[1].split('[ "$verdict" = ready ] || continue', 1)[0]
    assert note.index('"$(pause_state)"') < note.index("gh pr comment")
    ready_path = loop.split('[ "$verdict" = ready ] || continue', 1)[1]
    assert ready_path.index('"$(pause_state)"') < ready_path.index("gh pr merge")


FAKE_GH = """#!/bin/sh
echo "$@" >> "$FAKE_GH_LOG"
case "$1" in
  api) [ "$FAKE_GH_MODE" = fail ] && exit 1; cat "$FAKE_GH_BODY" ;;
esac
exit 0
"""


@pytest.mark.skipif(sys.platform == "win32", reason="shells out to bash (KAN-195)")
@pytest.mark.parametrize(
    ("mode", "body", "paused"),
    [
        ("fail", "[]", True),
        ("ok", '{"message": "Bad credentials"}', True),
        ("ok", json.dumps([_issue("auto-work-paused")]), True),
        ("ok", json.dumps([_issue("auto-work-paused", pull_request={"url": "x"})]), False),
        ("ok", "[]", False),
    ],
)
def test_sweep_pause_prefix_runs_with_a_fake_gh(tmp_path: Path, mode: str, body: str, paused: bool) -> None:
    import os
    import shutil
    import subprocess

    bash, jq = shutil.which("bash"), shutil.which("jq")
    if not bash or not jq:
        pytest.skip("needs bash and jq")
    run = _sweep_run()
    prefix = run[: run.index("# --- end of the pause check ---")]
    script = tmp_path / "prefix.sh"
    script.write_text(prefix + "gh pr list --label low-risk\necho reached-the-sweep\n", encoding="utf-8")
    fakebin = tmp_path / "bin"
    fakebin.mkdir()
    fake = fakebin / "gh"
    fake.write_text(FAKE_GH, encoding="utf-8")
    fake.chmod(0o755)
    (fakebin / "python3").symlink_to(sys.executable)  # the script calls python3
    (tmp_path / "body.json").write_text(body, encoding="utf-8")
    log = tmp_path / "gh.log"
    env = {
        "PATH": os.pathsep.join([str(fakebin), str(Path(jq).parent), str(Path(bash).parent)]),
        "RUNNER_TEMP": str(tmp_path),
        "REPO": "o/r",
        "FAKE_GH_MODE": mode,
        "GITHUB_OUTPUT": str(tmp_path / "github_output"),
        "FAKE_GH_BODY": str(tmp_path / "body.json"),
        "FAKE_GH_LOG": str(log),
        "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
    }
    done = subprocess.run([bash, str(script)], cwd=ROOT, env=env, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    calls = log.read_text(encoding="utf-8") if log.exists() else ""
    if paused:
        assert "Auto-work is paused" in done.stdout
        assert "reached-the-sweep" not in done.stdout
        assert "pr list" not in calls and "label create" not in calls
    else:
        assert "reached-the-sweep" in done.stdout
        assert "pr list" in calls


def test_daily_note_says_paused() -> None:
    run = next(s["run"] for s in _wf()["jobs"]["daily"]["steps"] if "run" in s)
    assert "pr_gate.py paused" in run and "Paused" in run and "|| pause=paused" in run
    assert "\\nPause: %s\\n" in run and '"$mode" "$pause"' in run


def test_merging_md_states_the_pause_rule() -> None:
    text = (ROOT / "docs" / "merging.md").read_text(encoding="utf-8")
    assert "While an open issue labelled `auto-work-paused` exists" in text


# KAN-298: every PR the gate merges needs a "Real check:" line with a link to a real $0 run.
RC_LINK = "https://github.com/o/r/actions/runs/1"


def test_merge_needs_a_real_check_line() -> None:
    for body in (None, "", "Summary only", 5):
        assert _ready(pr=_pr(body=body)) == (False, [gate.REAL_CHECK_REASON])
    assert _ready(pr=_pr(body=f"Real check: {RC_LINK} showed X"))[0] is True


def test_real_check_line_without_a_link_does_not_count() -> None:
    assert not gate.has_real_check("Real check: ran it by hand")
    assert not gate.has_real_check("Real check: https://")  # nothing after the scheme


def test_real_check_in_an_html_comment_does_not_count() -> None:
    hint = f"Real check: <!-- Required: a link, e.g. Real check: {RC_LINK} -->"
    assert not gate.has_real_check(hint)
    assert not gate.has_real_check(f"<!--\nReal check: {RC_LINK}\n-->")
    assert not gate.has_real_check(f"text\n<!-- unclosed\nReal check: {RC_LINK}")


def test_real_check_forms_that_count() -> None:
    assert gate.has_real_check(f"- **Real check:** {RC_LINK}")
    assert gate.has_real_check(f"**Real check**: {RC_LINK}")
    assert gate.has_real_check(f"## Real check\nReal check: see {RC_LINK}")
    assert gate.has_real_check(f"<!-- hint -->\nReal check: {RC_LINK}")


def test_real_check_needs_the_colon_form_and_the_link_on_the_same_line() -> None:
    assert not gate.has_real_check(f"Real checks are good {RC_LINK}")
    assert not gate.has_real_check(f"Real check\n{RC_LINK}")
    assert not gate.has_real_check(f"Real check:\n{RC_LINK}")
    assert not gate.has_real_check(f"See the Real check: {RC_LINK}")  # must start the line


def _cli_verdict(tmp_path: Path, pr: dict[str, Any], comments: list[dict[str, Any]], capsys: pytest.CaptureFixture[str]) -> str:
    def w(name: str, data: Any) -> str:
        f = tmp_path / name
        f.write_text(json.dumps(data), encoding="utf-8")
        return str(f)

    argv = [
        "merge-ready", "--pr", w("pr.json", pr), "--files", w("files.json", [{"filename": "docs/a.md"}]),
        "--checks", w("checks.json", GOOD_CHECKS), "--comments", w("comments.json", comments),
        "--status", w("status.json", GOOD_STATUS), "--proof", w("proof.json", GOOD_PROOF),
    ]  # fmt: skip
    assert gate.main(argv) == 0
    return capsys.readouterr().out.strip()


def test_cli_prints_no_real_check_only_when_it_is_the_only_reason(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    good = [_codex(), _marker()]
    assert _cli_verdict(tmp_path, _pr(body=""), good, capsys) == "no-real-check"
    assert _cli_verdict(tmp_path, _pr(body="", draft=True), good, capsys) == "not-ready"
    assert _cli_verdict(tmp_path, _pr(body=""), [], capsys) == "not-ready"


_RC = "Real check: https://github.com/o/r/actions/runs/1 showed X"
_WDW_389 = "Who did what: Plan: Opus · Scan: Haiku x2 · Code: Sonnet x1 · Verify: Opus · Review: Fable 5.2 (pending)"


def test_merge_refuses_a_pending_who_did_what_line() -> None:
    for line in (
        _WDW_389,
        "- **Who did what:** Plan: Opus · Review: Fable 5.2 (Pending)",
        "who did what: verify pending",
        "> ## _Who did what_: Review PENDING",
        "Who did what: Plan: Opus · Verify: Opus (in progress) · Review: Fable 5.2 (In Progress)",
        "\tWho did what: Review: pending",
    ):
        assert _ready(pr=_pr(body=f"{_RC}\n{line}\n")) == (False, [gate.PENDING_STEP_REASON]), line
    assert gate.has_pending_step("Who did what: Plan: Opus <!-- pending --> `pending`")


def test_a_finished_who_did_what_line_is_ready() -> None:
    for done in (
        "Who did what: Plan: Opus · Verify: Opus · Review: Fable 5.2 (PASS on 92e2157)",
        "Who did what: Plan: Opus · Verify: Opus (PASS on d3b940b) · Review: Fable 5.2 (PASS on d3b940b)",
    ):
        assert _ready(pr=_pr(body=f"{_RC}\n{done}\n")) == (True, ["all gates passed"])


def test_pending_outside_the_who_did_what_line_is_not_flagged() -> None:
    body = f"{_RC}\nWork is in progress elsewhere\nVerification state PENDING is kept\nWho did what: Plan: Opus · Spending: none\n"
    assert not gate.has_pending_step(body)
    assert _ready(pr=_pr(body=body)) == (True, ["all gates passed"])
    assert not gate.has_pending_step(None)
    assert not gate.has_pending_step(5)


@pytest.mark.parametrize(
    "line",
    [
        "Who did what: Plan: Opus · Review: Fable 5.2 (running)",
        "Who did what: Plan: Opus · Review: Fable 5.2 (Running)",
        "Who did what: Plan: Opus · Review: TBD",
        "Who did what: Plan: Opus · Review: tbd",
        "Who did what: Plan: Opus · Verify: in-progress",
        "Who did what: Plan: Opus · Verify: in_progress",
        "Who did what: Plan: Opus · Verify: in\u00a0progress",
        "Who did what: Plan: Opus · Verify: in \u2003 progress",
        "Who\u00a0did what: Review: pending",
        "Who did\u00a0what: Review: pending",
        "\u00a0Who did what: Review: pending",
        "- Who did what: Review: running",
        "> **Who did what:** Review: TBD",
        "1. Who\u00a0did\u00a0what: Verify: in-progress",
        "Who did what: Plan: Opus · Review: _pending_",
        "Who did what: Plan: Opus · Review: __TBD__",
        "Who did what: Plan: Opus · Verify: _in progress_",
        "Who did what: Plan: Opus · Verify: work_in_progress",
        "Who did what: Plan: Opus · Review: *running*",
    ],
)
def test_placeholder_words_are_flagged_on_a_who_did_what_line(line: str) -> None:
    assert gate.has_pending_step(f"{_RC}\n{line}\n")
    assert _ready(pr=_pr(body=f"{_RC}\n{line}\n")) == (False, [gate.PENDING_STEP_REASON])


@pytest.mark.parametrize(
    "line",
    [
        "Pending verification state is kept",
        "The run is running elsewhere, TBD later",
        "Who did what: Plan: Opus · Review: rerunning is fine",
        "Who did what: Plan: Opus · Review: TBDs are not the word",
        "Who did what: Plan: Opus · Review: progressive",
        "Who did what: Plan: Opus · Verify: in progressive mode",
        "Who did what: Plan: Opus · Verify: PASS",
        "Who did what: in\nprogress",
        "Who did what: Plan: Opus · Review: pending1",
    ],
)
def test_whole_words_only_and_other_lines_are_not_flagged(line: str) -> None:
    """Whole words only: "rerunning", "TBDs" and "progressive" are fine; a line break is not a space."""
    assert not gate.has_pending_step(f"{_RC}\n{line}\n")


@pytest.mark.parametrize(
    "body",
    [
        "## Who did what\n- Plan: Opus\n- Review: Fable 5.2 (pending)",
        "## Who did what\n\n- Plan: Opus\n- Review: running",
        "**Who did what:**\n1. Plan: Opus\n2. Verify: TBD",
        "## <b>Who did what</b>\n- Review: pending",
        "<strong>Who did what</strong>\n\n- Verify: running",
        "> - Who did what: Review: pending",
        "- > Who did what: Review: pending",
        "`Who did what`: Review: TBD",
        "| Who did what | pending |",
        "<b>Who did what</b>: Review: running",
        "<strong>Who did what:</strong> Review: in progress",
        "Who did what: Review: Fable 5.2 (queued)",
        "Who did what: Review: (waiting)",
        "Who did what: Review: waiting",
        "Who did what: Review: (not started)",
        "Who did what: Review: not-yet",
        "Who did what: Review: todo",
        "Who did what: Review: WIP",
        "Who did what: Review: (?)",
        "Who did what: Review: (...)",
        "Who did what: Review: (\u2026)",
        "Who did what: Review: pend\u200bing",
        "Who did what: Review: T\u200dBD",
        "Who\u200b did what: Review: pending",
        "Who did what: **Review:** running",
        "Who did what: Review: <b>running</b>",
        "Who did what: Plan: Opus \u00b7 **Review:** _waiting_ \u00b7 Code: Sonnet",
        "Who did what: Review: `?`",
        # Fable on 9a23f23: "running" anywhere, as on main.
        "Who did what: Review: running (Fable 5.2)",
        "Who did what: Review: running.",
        "Who did what: Review: Fable 5.2 running",
        "Who did what: Review: Fable 5.2 - running",
        "Who did what: Review: Fable 5.2 (still running)",
        "Who did what: Review: running / Verify: PASS",
        "Who did what: Review \u2014 running",
        "Who did what: Review: running!",
        'Who did what: Review: "running"',
        "Who did what: Verify: Opus (PASS; tests running green)",
        # Whole-status words before a full stop or an exclamation mark.
        "Who did what: Review: waiting.",
        "Who did what: Review: not started.",
        # The second Fable review on 3662eea: a nested label does not cut a heading section short.
        "## Who did what\nWho did what: Plan: Opus\n\n- Review: pending\n## Next",
        "Who did what: Review: todo!",
        # A heading with words after the label, a loose list and a sub-heading stay in the section.
        "## Who did what (stages)\n- Review: pending",
        "## Who did what\n- Plan: Opus\n\n- Review: pending",
        "## Who did what\nPlan: Opus\n### Review\npending",
        "## Who did what\n- Review: PASS\n\nReview: pending",
        # Codex on e9a74f1: a whole status in a table cell.
        "## Who did what\n| Stage | Result |\n|---|---|\n| Review | waiting |",
        "## Who did what\n| Fable | not started |",
        # A Markdown hard line break (two trailing spaces or a backslash) continues the label line.
        "Who did what: Plan: Opus  \nReview: pending",
        "Who did what: Plan: Opus\\\nReview: running",
    ],
)
def test_kan_309_review_more_forms_and_placeholders_are_flagged(body: str) -> None:
    assert gate.has_pending_step(f"{_RC}\n{body}\n")
    assert _ready(pr=_pr(body=f"{_RC}\n{body}\n")) == (False, [gate.PENDING_STEP_REASON])


@pytest.mark.parametrize(
    "body",
    [
        "Who did what: Review: Fable 5.2 (PASS, was waiting on CI)",
        "Who did what: Fable: not run (risky PR, not needs-vickey)",
        "Who did what: Scan: not run (light pipeline) \u00b7 Code: Opus",
        "Who did what: Plan: Opus \u00b7 Fable: not run",
        "Who did what: Plan: Opus \u00b7 Fable: not run \u00b7 Codex: clean",
        "## Who did what\n| Fable | not run |",
        "Who did what: Code: Sonnet x1 (not done by Codex)",
        "Who did what: Code: Sonnet (fixed the todo list bug)",
        "Who did what: Code: Opus (repo rules not yet updated)",
        "**Who did what:**\n- Review: PASS\n\nReview: pending",
        "## Who did what\n- Review: PASS\n## Notes\n- pending",
        "### Who did what\n- Review: PASS\n## Notes\n- pending",
        "Who did what: Plan: Opus · Review: Fable 5.2 (PASS)\n- Review: pending",
    ],
)
def test_kan_309_review_results_and_text_outside_the_section_are_not_flagged(body: str) -> None:
    """A word in a result ("was waiting on CI", "Fable: not run") is not a placeholder; a section ends at a blank line
    or heading, and an inline line does not pull in the lines after it."""
    assert not gate.has_pending_step(f"{_RC}\n{body}\n")


def test_kan_309_review_a_body_of_repeated_labels_is_checked_in_linear_time() -> None:
    """The verifier on #494: every bare label started a scan to the end of the body (15 s on a 65 KB body)."""
    import time

    body = "Who did what:\n" * 4681 + "- Review: PASS\n"  # about 65 KB, GitHub's body limit
    start = time.perf_counter()
    assert not gate.has_pending_step(body)
    assert gate.has_pending_step(body + "Who did what:\n- Review: pending\n")
    # Measured 0.09 s here; the quadratic scan took 15 s. A 2 s bound leaves a wide margin on a slow runner.
    assert time.perf_counter() - start < 2.0
    # Codex on 3662eea: a long run of spaces inside a label line made the hard-break regex quadratic (24 s).
    spaced = "Who did what: Code: Opus" + " " * 64000 + "PASS\nReview: PASS"
    start = time.perf_counter()
    assert not gate.has_pending_step(spaced)
    assert gate.has_pending_step("Who did what: Code: Opus" + " " * 64000 + "\nReview: pending")
    assert time.perf_counter() - start < 2.0


def test_pending_reason_names_every_placeholder_word() -> None:
    for word in (*gate.PLACEHOLDER_WORDS, *gate.WHOLE_STATUS_PLACEHOLDERS):
        assert word in gate.PENDING_STEP_REASON


# A frozen copy of main's compiled placeholder pattern before KAN-353 built it from the word tuples.
_FROZEN_SEP = r"(?:[^\S\r\n]|[-_])+"
_FROZEN_MARKUP = r"(?:[^\S\r\n]|[*_`~]|<[^<>\r\n]*>)*"
_FROZEN_PENDING_RE = re.compile(
    rf"(?<![^\W_])(?:pending|running|tbd|wip|queued|in{_FROZEN_SEP}progress)(?![^\W_])"
    rf"|(?:^|[(\[:|]){_FROZEN_MARKUP}(?:todo|waiting|not{_FROZEN_SEP}(?:started|yet)|\?+|\.\.\.|…){_FROZEN_MARKUP}"
    r"(?=$|[)\],;|·.!])",
    re.IGNORECASE,
)


def _placeholder_corpus() -> list[str]:
    words = [*gate.PLACEHOLDER_WORDS, *gate.WHOLE_STATUS_PLACEHOLDERS, "not run", "rerunning", "TBDs", "pending1",
             "_pending_", "work_in_progress", "spending", "notstarted", "not  yet", "not\u00a0yet", "in-progress",
             "in\u00a0progress", "in_progress", "in  -progress", "inprogress", "…", "??", "..", "....", "done"]
    wrappers = ["{}", "Review: {}", "Review: {}.", "(Review: {})", "- **Review:** {}", "| Review | {} |",
                "Review: <b>{}</b>", "x {} y", "tests {} green", "Review: Fable 5.2 (still {})", "a;{};b",
                "Review:\t{}!", "`{}`", "Review: {}\u00b7 next", "Review: {}, next", "Review:{}", "{}x", "x{}"]
    out = [w.format(word) for word in words for w in wrappers]
    out += [word.upper().join(("[", "]")) for word in words] + [word.title() for word in words]
    out += ["", "Who did what: Plan: Opus <!-- pending --> `pending`", "fixed the todo list", "Fable: not run"]
    return out


def test_the_placeholder_pattern_matches_exactly_what_it_matched_before_it_was_built_from_the_words() -> None:
    corpus = _placeholder_corpus()
    assert len(corpus) > 400
    for text in corpus:
        assert bool(gate._PENDING_RE.search(text)) == bool(_FROZEN_PENDING_RE.search(text)), text
    # The pattern still flags some and spares some, so the comparison above is not vacuous.
    assert any(gate._PENDING_RE.search(t) for t in corpus)
    assert not all(gate._PENDING_RE.search(t) for t in corpus)


def test_the_docs_that_list_the_placeholders_name_every_word() -> None:
    """KAN-353: reviewer.md, the pipeline skill and the local playbook tell people which words the gate refuses.
    A word added to a tuple in pr_gate.py has to be added there too. Symbols ("?", "...") are not checked."""
    docs = (".claude/agents/reviewer.md", ".claude/skills/pipeline/SKILL.md", "docs/local-playbook.md")
    for name in docs:
        text = (ROOT / name).read_text(encoding="utf-8").lower()
        for word in (*gate.PLACEHOLDER_WORDS, *gate.WHOLE_STATUS_PLACEHOLDERS):
            if word.replace(" ", "").isalpha():
                assert f'"{word.lower()}"' in text, f"{name} does not list the placeholder word {word!r}"


def test_needs_vickey_label_description_equals_the_gates_summary() -> None:
    """KAN-354: pr-gate.yml's label text and the gate's reason are one sentence; edit both together."""
    text = (ROOT / ".github" / "workflows" / "pr-gate.yml").read_text(encoding="utf-8").replace("\\\n", " ")
    calls = [c for c in re.findall(r"gh label (?:create|edit)[^\n]*", text) if "needs-vickey" in c.split("--")[0]]
    assert len(calls) == 1
    m = re.search(r'--description "([^"]*)"', calls[0])
    assert m, calls[0]
    assert m.group(1) == gate.NEEDS_VICKEY_SUMMARY, "label description must equal pr_gate.NEEDS_VICKEY_SUMMARY"
    assert len(gate.NEEDS_VICKEY_SUMMARY) <= 100


def test_every_paid_row_names_its_category() -> None:
    paid = [r for r in gate.CLASS_RULES if r.kind == "paid"]
    assert tuple(r.pattern for r in paid) == gate.PAID_RUN_PATTERNS
    for rule in paid:
        assert rule.category, f"paid row {rule.pattern} has no category"


def test_an_exempt_path_is_neither_paid_nor_named() -> None:
    assert not gate.is_paid_run_path("evals/recordings/x.json")
    assert gate.paid_category("evals/recordings/x.json") == gate.PAID_FALLBACK_CATEGORY


def test_classify_names_the_kind_of_each_needs_vickey_file() -> None:
    cases = {
        ".github/workflows/benchmark.yml": "workflow or action file",
        ".github/actions/x/action.yml": "workflow or action file",
        "scripts/pr_gate.py": "merge check",
        "scripts/gate_common.py": "merge check",
        "scripts/post_review_check.py": "merge check",
        "tests/ci/test_pr_gate.py": "merge check",
        "docs/verifier-app.md": "merge check",
        "src/operon/models/usage.py": "cost or model file",
        "src/operon/clients/gemini.py": "cost or model file",
        "src/operon/api/run_usage/x.py": "cost or model file",
        "evals/live_bench.py": "eval or script file",
        "scripts/other.py": "eval or script file",
        "infra/gcp/main.tf": "cloud infrastructure",
        ".claude/settings.json": ".claude config",
        ".mcp.json": ".claude config",
    }
    for name, kind in cases.items():
        risk, why = gate.classify([CF(name, "modified")], False)
        assert risk == "needs-vickey", name
        assert why == [f"needs-vickey, not merged by the gate ({kind}): {name}"], name


def test_a_needs_vickey_pr_also_shows_a_pending_who_did_what_line() -> None:
    waits = f"needs-vickey, not merged by the gate: {gate.NEEDS_VICKEY_SUMMARY}"
    pending = _pr(body=f"{_RC}\n{_WDW_389}", labels=[{"name": "needs-vickey"}])
    assert _ready(pr=pending, risk="needs-vickey") == (False, [waits, gate.PENDING_STEP_REASON])
    clean = _pr(body=f"{_RC}\nWho did what: Plan: Opus · Review: Fable 5.2 (PASS)\n", labels=[{"name": "needs-vickey"}])
    assert _ready(pr=clean, risk="needs-vickey") == (False, [waits])
    tbd = _pr(body="Who did what: Review: TBD", labels=[{"name": "needs-vickey"}])
    assert _ready(pr=tbd, risk="needs-vickey") == (False, [waits, gate.PENDING_STEP_REASON])


def test_missing_real_check_and_pending_give_both_reasons_and_not_ready(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pr = _pr(body=_WDW_389)
    ok, why = _ready(pr=pr)
    assert not ok and why == [gate.REAL_CHECK_REASON, gate.PENDING_STEP_REASON]
    assert _cli_verdict(tmp_path, pr, [_codex(), _marker()], capsys) == "not-ready"
    assert _cli_verdict(tmp_path, _pr(body=f"{_RC}\n{_WDW_389}"), [_codex(), _marker()], capsys) == "not-ready"


def test_sweep_notes_a_missing_real_check_once_per_head_and_never_merges_it() -> None:
    loop = _sweep_run().split("while read -r n", 1)[1]
    branch = loop.split('[ "$verdict" = no-real-check ]', 1)[1].split('[ "$verdict" = ready ] || continue', 1)[0]
    assert "operon-gate-real-check: $sha" in branch
    assert "github-actions[bot]" in branch and "contains($m)" in branch  # dedupe on the bot and the head sha
    assert "--body-file" in branch and "gh pr comment" in branch
    assert "before the first code block, quote or HTML in the description. Put it on its own top-level line near the top." in branch
    assert branch.index('"$(pause_state)"') < branch.index("gh pr comment")
    assert "gh pr merge" not in branch and "--add-label" not in branch
    assert "\n    continue\n" in branch


def test_real_check_prefix_forms_and_top_level_only() -> None:
    line = f"Real check: {RC_LINK}"
    for text in (f"1. {line}", f"2) {line}", f"+ {line}", f"- {line}", f"## {line}", f"- **Real check:** {RC_LINK}"):
        assert gate.has_real_check(text), text
    for text in (f"> {line}", f"- > {line}", f"  {line}", f"\t{line}", f"- Proof\n    - {line}", f"    {line}"):
        assert not gate.has_real_check(text), text  # quoted or indented: not a top-level line (nested bullets too)


def test_real_check_must_come_before_any_code_block() -> None:
    line = f"Real check: {RC_LINK}"
    assert gate.has_real_check(f"{line}\n```\ncode\n```")
    assert not gate.has_real_check(f"```\n{line}\n```")
    assert not gate.has_real_check(f"```\ncode\n```\n{line}")  # after a normal closed code block
    assert not gate.has_real_check(f"~~~\ncode\n~~~\n{line}")
    assert not gate.has_real_check(f"> ```text\n> {line}\n> ```")
    assert not gate.has_real_check(f"- ```text\n  {line}\n  ```")
    assert not gate.has_real_check(f"> - ```text\n> - {line}\n> - ```")
    assert not gate.has_real_check(f"1. ```\n{line}")
    # Codex round 3, reproducer 1: a "- ```" line inside a top-level fence does not close it.
    assert not gate.has_real_check(f"```\n- ```\n{line}\n```")
    # Codex round 3, reproducer 2: indented text with no parent list is code and does not count.
    assert not gate.has_real_check(f"intro\n\n    - {line}")
    # The scan stops at a fence-like line even inside an HTML comment.
    assert not gate.has_real_check(f"<!--\n```\n-->\n{line}")


def test_real_check_html_comments_and_line_breaks() -> None:
    line = f"Real check: {RC_LINK}"
    assert not gate.has_real_check(f"<!-- hint\n{line}\n-->")  # a comment spanning lines
    assert not gate.has_real_check(f"x\n<!-- unclosed\n{line}")
    assert gate.has_real_check(f"<!-- a --> <!-- b -->\n{line}")
    assert gate.has_real_check(f"intro\r\n{line}") and gate.has_real_check(f"intro\r{line}")
    for sep in ("\x0b", "\x0c", "\x85", "\u2028", "\u2029"):
        assert not gate.has_real_check(f"intro{sep}{line}"), repr(sep)  # not a line break: still one line


def test_real_check_stops_at_html_quotes_and_open_code_spans() -> None:
    line = f"Real check: {RC_LINK}"
    for before in (
        "<pre>",
        "<details>",
        "<div hidden>",
        '<img alt="',
        "</p>",
        "> quote",
        "- > quote",
        "text with `an open span",
        "x ``` y",
    ):
        assert not gate.has_real_check(f"{before}\n{line}"), before
    assert not gate.has_real_check(f'<img alt="\n{line}\n">')  # the tag spans two lines
    assert not gate.has_real_check(f"> lazy\n{line}")  # a lazy blockquote continuation
    assert not gate.has_real_check(f"`two-line\n{line}\nspan`")
    assert not gate.has_real_check(f"<!-- x -->{line}")  # a comment before the words: not as written
    assert not gate.has_real_check(f"Real check: <!-- {RC_LINK} -->")  # the link is only in a comment
    # Things before it that must not stop the scan.
    assert gate.has_real_check(f"See <https://example.com/x> and <http://a.b>\n{line}")
    assert gate.has_real_check(f"Uses `code` and <!-- <pre> -->\n{line}")
    assert gate.has_real_check(f"{line} <!-- trailing note -->")
    assert gate.has_real_check(f"{line}\n<pre>")  # after the line, anything goes



def test_real_check_stops_at_any_unmatched_code_span() -> None:
    line = f"Real check: {RC_LINK}"
    assert not gate.has_real_check(f"``example\n{line}\nexample``")  # an even-length run with no partner on its line
    assert not gate.has_real_check(f"x ``` y\n{line}")  # a mid-line triple run is not a fence but is unmatched
    assert not gate.has_real_check(f"`a``b\n{line}")  # runs of different lengths do not close each other
    assert not gate.has_real_check(f"`a` `b\n{line}")
    assert gate.has_real_check(f"Uses ``a`b`` here\n{line}")  # a matched double-backtick span holding a backtick
    assert gate.has_real_check(f"Uses `code` and ```x``` spans\n{line}")
    assert gate.has_real_check(f"Fixes `has_real_check`: see `tests/ci/test_pr_gate.py`.\n\n{line} showed X")


def test_real_check_reads_code_spans_as_text_not_html() -> None:
    line = f"Real check: {RC_LINK}"
    assert gate.has_real_check(f"Uses `<path>` and `<action>`\n{line}")
    assert gate.has_real_check(f"Code span `<pre>` and `<!-- x` (no close)\n{line}")
    assert gate.has_real_check(f"Real check: {RC_LINK} showed `Step N: <action>`")
    assert gate.has_real_check(f"A `<!-- not a comment` here\n{line}")  # a span's <!-- opens no comment
    assert gate.has_real_check(f"``a <b> `c` ``\n{line}")
    assert not gate.has_real_check(f"<?\n{line}\n?>")  # a processing instruction
    assert not gate.has_real_check(f"<!DOCTYPE x>\n{line}")
    assert not gate.has_real_check(f"<![CDATA[\n{line}")
    assert not gate.has_real_check(f"Uses <path> raw\n{line}")  # outside a span it is a tag
    assert not gate.has_real_check(f"`<pre>` then <pre>\n{line}")
    assert not gate.has_real_check(f"<!-- c --> <details>\n{line}")  # a comment does not hide a tag after it
    assert gate.has_real_check(f"<!-- c `unmatched -->\n{line}")  # backticks inside a comment are skipped
    assert not gate.has_real_check(f"Real check: <!-- {RC_LINK} -->")  # the link must be outside comments


@pytest.mark.parametrize("path", gate.EVALS_FREE + gate.SCRIPTS_FREE)
def test_an_edit_to_a_free_eval_or_script_is_risky(path: str) -> None:
    assert gate.classify([CF(path)], False)[0] == "risky"
    for status in ("added", "removed", "copied"):
        assert gate.classify([CF(path, status)], False)[0] == "needs-vickey", (path, status)
    assert gate.classify([CF(path, "renamed", "docs/a.md")], False)[0] == "needs-vickey"
    assert gate.classify([CF("docs/a.md", "renamed", path)], False)[0] == "needs-vickey"


@pytest.mark.parametrize(
    "path",
    [
        "evals/live_tasks.py",
        "evals/hard_tasks.py",
        "evals/live_bench.py",
        "evals/osworld.py",
        "evals/live_desktop_bench.py",
        "evals/grounding.py",
        "evals/bench_batch.py",
        "evals/judge_check.py",
        "evals/dashboard.py",
        "evals/desktop_probe.ps1",
        "evals/leaderboard/x.json",
        "evals/seasons/x.py",
        "evals/new_module.py",
        "evals/Harness.py",
        "scripts/pr_gate.py",
        "scripts/bench-runners/x.sh",
        "scripts/osworld-vm/x.sh",
        "scripts/azure-desktop-runner/x.ps1",
        "scripts/edge-policies.ps1",
        "scripts/new_script.py",
    ],
)
def test_every_other_eval_and_script_still_needs_vickey(path: str) -> None:
    assert gate.classify([CF(path)], False)[0] == "needs-vickey"


def test_a_free_eval_edit_next_to_a_paid_one_needs_vickey() -> None:
    assert gate.classify([CF("evals/harness.py"), CF("evals/live_bench.py")], False)[0] == "needs-vickey"


@pytest.mark.parametrize("path", gate.EVALS_FREE + gate.SCRIPTS_FREE)
def test_every_free_path_is_a_real_file(path: str) -> None:
    assert (ROOT / path).is_file(), path
    assert gate.is_paid_run_path(path)  # listed under a paid pattern: the allowlist is the exception



@pytest.mark.parametrize(
    "path",
    [
        ".claude/skills/pipeline/SKILL.txt",
        ".claude/skills/pipeline/sub/x.md",
        ".claude/skills/SKILL.md",
        ".claude/skills/../settings.md",
        ".claude/skills/./x.md",
        ".claude/skills/.hidden/SKILL.md",
        ".claude/skills/pipeline/.md",
        ".claude/Skills/pipeline/SKILL.md",
        "src/.claude/skills/pipeline/SKILL.md",
        ".claude/commands/x.md",
        ".claude/hooks/x.md",
        ".claude/settings.local.json",
    ],
)
def test_other_claude_paths_still_need_vickey(path: str) -> None:
    for status in ("modified", "added", "removed"):
        risk = gate.classify([CF(path, status)], False)[0]
        assert risk == "needs-vickey", (path, status)


@pytest.mark.parametrize("status", ["modified", "renamed"])
def test_a_free_file_that_has_a_previous_name_still_needs_vickey(status: str) -> None:
    """A rename is never an edit, even of a free module: `renamed` must stay in _free_exception (fail closed)."""
    for path in (*gate.EVALS_FREE, *gate.SCRIPTS_FREE):
        assert gate.classify([CF(path, status, "docs/a.md")], False)[0] == "needs-vickey", (path, status)


def test_the_merge_check_and_cost_files_still_need_vickey() -> None:
    for path in (
        "scripts/pr_gate.py",
        "tests/ci/test_pr_gate.py",
        ".github/workflows/pr-gate.yml",
        "src/operon/models/usage.py",
        ".claude/agents/verifier.md",
        ".mcp.json",
    ):
        assert gate.classify([CF(path)], False)[0] == "needs-vickey", path



# The eval import guard: a drift check, not a security check (see the EVALS_FREE comment in scripts/pr_gate.py).
_DOTTED = re.compile(r"\bevals((?:\.\w+)+)")  # evals.harness, python -m evals.harness, import_module("evals.harness")
_PATH = re.compile(r"\bevals[/\\]+((?:\w+[/\\]+)*\w+)\.py\b")  # evals/harness.py, evals\harness.py
_DASH_M = re.compile(r"-m[\s'\",]+evals(?![\w./\\])")  # python -m evals runs evals/__main__.py
_GATE_PATH = "scripts/pr_gate.py"
_GATE_PATH_LISTS = ("CLASS_RULES", "EVALS_FREE", "EVALS_REPORT_HELPERS", "SCRIPTS_FREE")  # rows and the derived lists, which name eval files


def _prefixes(dotted: str) -> set[str]:
    parts = dotted.split(".")
    return {".".join(parts[:i]) for i in range(1, len(parts) + 1)}


def _free_modules() -> set[str]:
    return {Path(p).with_suffix("").as_posix().replace("/", ".") for p in gate.EVALS_FREE}


# Eval modules that are still needs-vickey: judge_check calls the paid judge model, and live_desktop_bench is run by
# hand by scripts/azure-desktop-runner/setup-runner.ps1 (its comment names it; the drift check reads that).
# evals.waa (KAN-184) left this set when a paid workflow started running it (now waa-bench.yml).
# evals.practice_screens (KAN-577) calls a paid model when run by hand, and evals.practice imports it: both stay
# needs-vickey.
# evals.month_budget (KAN-713) holds the month's cap and says whether a paid run may spend: only Vickey merges it.
_UNREACHED_BUT_WAITING = {"evals.judge_check", "evals.live_desktop_bench", "evals.month_budget", "evals.practice",
                          "evals.practice_screens"}


def _helper_modules() -> set[str]:
    return {Path(p).with_suffix("").as_posix().replace("/", ".") for p in gate.EVALS_REPORT_HELPERS}


def _evals_modules() -> dict[str, Path]:
    def mod(p: Path) -> str:
        parts = list(p.relative_to(ROOT).with_suffix("").parts)
        return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)

    return {mod(p): p for p in (ROOT / "evals").rglob("*.py")}


_DOC_OWNERS = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def _has_docstring(node: ast.AST) -> bool:
    body = getattr(node, "body", [])
    first = body[0] if body else None
    return isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str)


def _text_refs(text: str) -> set[str]:
    found: set[str] = set()
    for m in _DOTTED.finditer(text):
        found |= _prefixes("evals" + m.group(1))
    for m in _PATH.finditer(text):
        found |= _prefixes("evals." + re.sub(r"[/\\]+", ".", m.group(1)))
    if _DASH_M.search(text):
        found |= {"evals", "evals.__main__"}
    return found


@cache
def _refs(rel: str, text: str, pkg: str = "") -> frozenset[str]:
    """The names of eval modules (and their parents) a source imports or runs.

    Python files: imports, plus the plain text forms in string constants (docstrings and comments are prose).
    Any other file: the plain text forms in its text.
    """
    tree = None
    if rel.endswith(".py"):
        try:
            tree = ast.parse(text)
        except SyntaxError:
            pass
    found: set[str] = set()
    if tree is None:
        found |= _text_refs(text)
    else:
        docs = {id(n.body[0].value) for n in ast.walk(tree) if isinstance(n, _DOC_OWNERS) and _has_docstring(n)}
        constants = [n for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, (str, bytes))]
        strings = [repr(n.value) for n in constants if id(n) not in docs]
        found |= _text_refs("\n".join(strings))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    found |= _prefixes(a.name)
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    parts = pkg.split(".") if pkg else []
                    base = ".".join(parts[: len(parts) - (node.level - 1)] + ([node.module] if node.module else []))
                found |= _prefixes(base) | {f"{base}.{a.name}" for a in node.names}
    return frozenset(n for n in found if n.split(".")[0] == "evals")


def _without_gate_path_lists(text: str) -> str:
    """The gate's source with its own lists of free paths (which name eval files) cut out, found with ast."""
    tree = ast.parse(text)
    lines = text.split("\n")
    for name in _GATE_PATH_LISTS:
        hits = [
            n
            for n in tree.body
            if (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets))
            or (isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and n.target.id == name)
        ]
        assert len(hits) == 1, name
        first, last = hits[0].lineno, hits[0].end_lineno or hits[0].lineno
        lines[first - 1 : last] = [""] * (last - first + 1)
    return "\n".join(lines)


def _source_text(path: Path) -> str:
    text = path.read_text(encoding="utf-8", errors="replace")
    return _without_gate_path_lists(text) if path == ROOT / _GATE_PATH else text


def _entry_point_sources(root: Path = ROOT) -> list[Path]:
    """The files scanned for references to eval modules, besides the eval modules themselves.

    The non-offline workflows, .github/actions, evals/*.ps1, and every file under scripts/, docker/, infra/ and src/
    except __pycache__. Files named exactly CLAUDE.md are skipped: they are lesson prose that nothing runs.
    """
    sources = [wf for wf in _workflow_files(root) if wf.name not in OFFLINE_WORKFLOWS]
    sources += [p for p in (root / ".github" / "actions").rglob("*") if p.is_file()]
    sources += list((root / "evals").glob("*.ps1"))
    for folder in ("scripts", "docker", "infra", "src"):
        found = [p for p in (root / folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts]
        sources += [p for p in found if p.name != "CLAUDE.md"]
    return sources


def _paid_eval_closure(extra: dict[str, str] | None = None) -> set[str]:
    """The eval modules a paid entry point can reach by import or by running them.

    A drift check, not a security check: see the EVALS_FREE comment in scripts/pr_gate.py.
    Seeds: only what the scanned entry-point files name (KAN-319). ``extra`` adds synthetic sources.
    """
    mods = _evals_modules()
    stack: list[str] = []
    for src in _entry_point_sources():
        stack += _refs(src.relative_to(ROOT).as_posix(), _source_text(src))
    for rel, text in (extra or {}).items():
        stack += _refs(rel, text)
    seen: set[str] = set()
    while stack:
        m = stack.pop()
        if m in seen or m not in mods:
            continue
        seen.add(m)
        pkg = m if mods[m].name == "__init__.py" else m.rpartition(".")[0]
        stack += _refs(mods[m].relative_to(ROOT).as_posix(), mods[m].read_text(encoding="utf-8"), pkg)
    return seen


@pytest.mark.parametrize(
    ("rel", "text", "expected"),
    [
        ("x.py", "import evals.harness", {"evals", "evals.harness"}),
        ("x.py", "from evals import scenarios, harness as h", {"evals", "evals.scenarios", "evals.harness"}),
        (
            "x.py",
            "from evals.leaderboard.season import x",
            {"evals", "evals.leaderboard", "evals.leaderboard.season", "evals.leaderboard.season.x"},
        ),
        ("x.py", "import os\nfrom operon import evals_like", set()),
        ("x.py", 'importlib.import_module("evals.judge_check")', {"evals", "evals.judge_check"}),
        ("x.py", 'subprocess.run(["python", "-m", "evals"])', {"evals", "evals.__main__"}),
        ("x.sh", "python -m evals", {"evals", "evals.__main__"}),
        ("x.sh", "python -m evals.harness --x", {"evals", "evals.harness"}),
        ("x.sh", "cp evals/scripted_recordings.py out", {"evals", "evals.scripted_recordings"}),
        ("x.bat", "copy evals\\season2\\browser.py x", {"evals", "evals.season2", "evals.season2.browser"}),
        ("x.yml", "run: echo hi", set()),
        # docstrings and comments are prose
        ("x.py", '"""python -m evals.harness"""\n# evals/harness.py\nx = 1', set()),
        ("x.py", "from . import b\nfrom .c import d", set()),  # relative imports outside evals name no eval module
    ],
)
def test_eval_module_references_are_read_from_imports_and_plain_text(rel: str, text: str, expected: set[str]) -> None:
    assert _refs(rel, text) == expected


def test_relative_imports_inside_the_evals_package_are_resolved() -> None:
    found = _refs("evals/a.py", "from . import b\nfrom .c import d", "evals")
    assert found == {"evals", "evals.b", "evals.c", "evals.c.d"}
    assert _refs("evals/s/a.py", "from .. import b", "evals.s") == {"evals", "evals.b"}


@pytest.mark.parametrize(
    ("rel", "text", "reached"),
    [
        ("scripts/x.sh", "python -m evals.harness", {"evals.harness"}),
        # evals/__main__.py imports harness and scenarios, and scenarios imports harness.
        ("scripts/x.sh", "python -m evals", {"evals.__main__", "evals.harness", "evals.scenarios"}),
        ("scripts/x.py", "from evals import scenarios", {"evals.scenarios", "evals.harness"}),
        ("scripts/x.py", "import evals.scripted_recordings", {"evals.scripted_recordings"}),
        ("scripts/x.sh", "cp evals/scripted_recordings.py out", {"evals.scripted_recordings"}),
        ("scripts/x.sh", "echo hi", set()),
    ],
)
def test_a_paid_source_that_runs_a_free_module_reaches_what_it_imports(rel: str, text: str, reached: set[str]) -> None:
    assert _free_modules() & _paid_eval_closure({rel: text}) == reached


def test_the_gate_file_is_read_without_its_path_lists() -> None:
    gate_text = (ROOT / _GATE_PATH).read_text(encoding="utf-8")
    # nothing else in the gate names an eval module
    assert _refs(_GATE_PATH, _without_gate_path_lists(gate_text)) == set()
    # the free-path lists name exactly the free modules
    assert _refs(_GATE_PATH, gate_text) == {"evals"} | _free_modules() | _helper_modules()
    cut = _without_gate_path_lists(gate_text + "\nimportlib.import_module('evals.harness')\n")
    assert _refs(_GATE_PATH, cut) == {"evals", "evals.harness"}
    with pytest.raises(AssertionError):
        _without_gate_path_lists("EVALS_FREE = ()\n")  # a missing path list is an error, not a silent pass


def test_the_entry_point_sources_include_actions_scripts_docker_infra_and_src(tmp_path: Path) -> None:
    files = {
        ".github/actions/x/action.yml",
        ".github/workflows/paid.yaml",
        ".github/workflows/paid2.yml",
        "scripts/a.bat",
        "docker/Dockerfile",
        "infra/main.tf",
        "src/operon/x.py",
        "evals/run.ps1",
    }
    for rel in files | {".github/workflows/ci.yml", ".github/workflows/security.yml"}:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x", encoding="utf-8")
    assert {p.relative_to(tmp_path).as_posix() for p in _entry_point_sources(tmp_path)} == files


def test_the_entry_point_sources_leave_out_folder_lesson_files(tmp_path: Path) -> None:
    lessons = {"scripts/CLAUDE.md", "src/operon/agent/CLAUDE.md"}
    listed = {"scripts/run.sh", "scripts/notes.md", "scripts/CLAUDE.md.sh", "src/operon/agent/x.py"}
    for rel in lessons | listed:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x", encoding="utf-8")
    assert {p.relative_to(tmp_path).as_posix() for p in _entry_point_sources(tmp_path)} == listed


def test_no_free_eval_module_is_imported_by_a_paid_entry_point() -> None:
    closure = _paid_eval_closure()
    free = _free_modules()
    assert free
    reached = sorted(free & closure)
    unreached = set(_evals_modules()) - closure
    # equality: a newly unreached module shows up here too, and the free list must name it (or it is reached)
    waiting = unreached & _UNREACHED_BUT_WAITING  # reached or not, these must never be free
    assert not free & _UNREACHED_BUT_WAITING
    assert unreached - waiting == free, f"reached free modules: {reached}; unreached, not free: {sorted(unreached - waiting - free)}"


def test_the_free_script_is_not_run_by_a_paid_entry_point() -> None:
    for src in _entry_point_sources():
        if src not in (ROOT / "scripts" / "red_test_check.py", ROOT / _GATE_PATH):
            assert "red_test_check" not in src.read_text(encoding="utf-8", errors="replace"), src.name
    assert "red_test_check" not in _without_gate_path_lists((ROOT / _GATE_PATH).read_text(encoding="utf-8"))


def test_no_paid_entry_point_runs_pytest() -> None:
    """The guard reads imports and names, not tests/: a paid job that ran pytest could import a free module from there.

    So no scanned file (besides *.egg-info) and no paid eval module names pytest, except the free script in
    SCRIPTS_FREE and the gate, which names it in comments.
    """
    free = {ROOT / p for p in gate.SCRIPTS_FREE}
    sources = [p for p in _entry_point_sources() if not any(part.endswith(".egg-info") for part in p.parts)]
    sources += [p for m, p in _evals_modules().items() if m not in _free_modules() | _helper_modules()]
    for src in sources:
        if src not in free and src != ROOT / _GATE_PATH:
            assert "pytest" not in src.read_text(encoding="utf-8", errors="replace"), src.relative_to(ROOT)


@pytest.mark.parametrize(
    "path",
    [
        "evals/__init__.py",
        "evals/run_video.py",
        "evals/app_tasks.py",
        "evals/hybrid_state.py",
        "evals/safety_tasks.py",
        "evals/webarena_free.py",
        "evals/sanity.py",
        "evals/sanity_free.py",
        "evals/gemini_stub.py",
        "scripts/sanity-setup.sh",
        "evals/webarena_prompt.txt",  # KAN-496: a paid run reads it, so it is not a .md (docs under evals/ are risky)
    ],
)
def test_eval_modules_a_paid_job_imports_wait_for_vickey(path: str) -> None:
    assert gate.classify([CF(path)], False)[0] == "needs-vickey"



@pytest.mark.parametrize("name", sorted(REAL_WF))
def test_every_workflow_edit_waits_whatever_its_text_except_free_workflow_edits(name: str) -> None:
    """A text check of workflow YAML kept missing tricks over four review rounds.

    So no workflow is approved by scanning its text. Only an edit to a file named in WORKFLOWS_FREE is risky (KAN-319);
    adding, removing or renaming even those waits.
    """
    path = f".github/workflows/{name}"
    edit_expected = "risky" if path in gate.WORKFLOWS_FREE else "needs-vickey"
    assert gate.classify([CF(path)], False)[0] == edit_expected, name
    for status in ("added", "removed"):
        assert gate.classify([CF(path, status)], False)[0] == "needs-vickey", (name, status)
    assert gate.classify([CF(path, "renamed", path.replace(".yml", "2.yml"))], False)[0] == "needs-vickey"
    assert gate.classify([CF(path.replace(".yml", "2.yml"), "renamed", path)], False)[0] == "needs-vickey"
    assert gate.classify([CF(path, "renamed", "docs/x.yml")], False)[0] == "needs-vickey"
    assert gate.classify([CF("docs/x.yml", "renamed", path)], False)[0] == "needs-vickey"



def test_no_entry_point_runs_an_eval_report_helper_directly() -> None:
    """The helpers are risky edits because paid eval modules only read reports with them (KAN-319): drift check."""
    sources = [p for p in _entry_point_sources() if not any(part.endswith(".egg-info") for part in p.parts)]
    for src in sources:
        refs = _refs(src.relative_to(ROOT).as_posix(), _source_text(src))
        assert not refs & _helper_modules(), src.relative_to(ROOT)


def test_an_eval_report_helper_imports_no_eval_module_but_another_helper() -> None:
    helpers = _helper_modules()
    assert helpers
    for rel in gate.EVALS_REPORT_HELPERS:
        refs = _refs(rel, (ROOT / rel).read_text(encoding="utf-8"), "evals")
        assert refs - helpers - {"evals"} == set(), (rel, sorted(refs - helpers))


def test_every_eval_report_helper_is_a_real_file_under_a_paid_pattern() -> None:
    for path in gate.EVALS_REPORT_HELPERS:
        assert (ROOT / path).is_file(), path
        assert gate.is_paid_run_path(path)
        assert path not in gate.EVALS_FREE


def test_the_closure_seeds_only_from_entry_points() -> None:
    assert _paid_eval_closure() == set(_evals_modules()) - _free_modules() - (_UNREACHED_BUT_WAITING - {"evals.live_desktop_bench"})
    assert "evals.live_bench" in _paid_eval_closure({"scripts/x.sh": "python -m evals.live_bench"})


def test_a_docs_rename_waits_when_either_name_is_not_docs() -> None:
    for files in (
        [CF("evals/x.py", "renamed", "evals/x.md")],
        [CF("evals/x.md", "renamed", "evals/x.py")],
        [CF("infra/a.md", "renamed", "infra/main.tf")],
        [CF("scripts/a.md", "renamed", "scripts/pr_gate.py")],
    ):
        assert gate.classify(files, False)[0] == "needs-vickey", files


# Drift checks for WORKFLOWS_FREE (KAN-319): honest drift, not a security check. The list is by file name; these
# only notice a listed workflow starting to look like a paid one.
_PAID_WORKFLOWS = (
    "benchmark.yml", "grounding.yml", "osworld-bench.yml", "mind2web.yml", "webarena.yml", "sanity.yml", "webgames.yml",
    "run-room-live.yml", "gate-dryrun.yml", "gate-dryrun-called.yml", "vpi-bench.yml",
    "osworld-v2-bench.yml", "waa-bench.yml", "osworld-vm-start.yml", "osworld-vm-stop.yml",
    "osworld-full-bench.yml",
)
_PAID_WORDS = (
    "paid-runs",
    "environment:",
    "secrets.GEMINI",
    "secrets.OPENAI",
    "secrets.ANTHROPIC",
    "uses: ./.github/workflows/",
    "secrets: inherit",
)


def test_fork_pr_guard_is_not_a_free_workflow() -> None:
    path = ".github/workflows/fork-pr-guard.yml"
    assert path not in gate.WORKFLOWS_FREE
    assert not (ROOT / path).is_file()


def test_drift_every_free_workflow_exists_and_is_not_a_paid_one() -> None:
    for path in gate.WORKFLOWS_FREE:
        assert (ROOT / path).is_file(), path
        assert gate.is_paid_run_path(path)  # listed under a paid pattern: the allowlist is the exception
        assert Path(path).name not in _PAID_WORKFLOWS, path


@pytest.mark.parametrize("path", gate.WORKFLOWS_FREE)
def test_drift_a_free_workflow_names_no_paid_environment_key_or_caller(path: str) -> None:
    text = (ROOT / path).read_text(encoding="utf-8")
    assert _paid_words_in(text) == [], path
    assert _job_level_uses(text) == [], path


def _paid_words_in(text: str) -> list[str]:
    folded = text.casefold()  # GitHub expression names are case-insensitive
    return [word for word in _PAID_WORDS if word.casefold() in folded]


def _job_level_uses(text: str) -> list[str]:
    """Jobs with a job-level `uses` key (a reusable workflow call, however quoted); a step's `uses` is an action."""
    doc = yaml.safe_load(text)
    return [name for name, job in (doc.get("jobs") or {}).items() if isinstance(job, dict) and "uses" in job]


# Drift check, not a security check: the secrets each free workflow reads today. A risky edit that reaches a new one
# (dashboard-data gaining RUNNER_ADMIN_TOKEN, say) fails here and so needs this test changed, which is needs-vickey.
_FREE_WORKFLOW_SECRETS = {
    ".github/workflows/ci.yml": set(),
    ".github/workflows/security.yml": set(),
    ".github/workflows/red-test.yml": set(),
    ".github/workflows/dashboard-data.yml": {"BLOB_READ_WRITE_TOKEN", "DATABASE_URL", "SLACK_WEBHOOK_URL"},
}


# Comment lines that say "secrets" without using the context: the only harmless spellings today.
_HARMLESS_SECRETS_LINES = {
    "# Both secrets are optional: without them the results are imported on their own.",
    "name: Secrets (gitleaks)",  # a job name, which matches now that the check ignores case
}


def _secrets_uses(text: str) -> tuple[set[str], list[str]]:
    """Every `secrets` word in the text: the names read as `secrets.NAME`, and each other spelling as its line."""
    names: set[str] = set()
    other: list[str] = []
    for line in text.splitlines():
        for m in re.finditer(r"\bsecrets\b", line, re.I):
            named = re.match(r"\.([A-Za-z0-9_]+)", line[m.end() :])
            if named:
                names.add(named.group(1))
            elif line.strip() not in _HARMLESS_SECRETS_LINES:
                other.append(line.strip())
    return names, other


def _secrets_in(text: str) -> set[str]:
    return _secrets_uses(text)[0]


def _job_environments(text: str) -> list[str]:
    """Jobs with an `environment` key in the parsed YAML (catches the complex-key spelling `? environment`)."""
    doc = yaml.safe_load(text)
    return [name for name, job in (doc.get("jobs") or {}).items() if isinstance(job, dict) and "environment" in job]


@pytest.mark.parametrize("path", gate.WORKFLOWS_FREE)
def test_drift_a_free_workflow_reads_only_the_secrets_it_reads_today(path: str) -> None:
    assert path in _FREE_WORKFLOW_SECRETS
    text = (ROOT / path).read_text(encoding="utf-8")
    assert _secrets_uses(text) == (_FREE_WORKFLOW_SECRETS[path], []), path
    assert _job_environments(text) == [], path


# Drift check: the top-level permissions and the trigger set each free workflow has today. Deleting the block (which
# would default the token wide) or adding a trigger such as pull_request_target or workflow_run changes this.
_MISSING = "<missing>"
_FREE_WORKFLOW_PERMISSIONS: dict[str, object] = {
    ".github/workflows/ci.yml": {"contents": "read"},
    ".github/workflows/security.yml": {"contents": "read"},
    ".github/workflows/red-test.yml": {"contents": "read"},
    ".github/workflows/dashboard-data.yml": {"contents": "read", "actions": "read"},
}
_FREE_WORKFLOW_TRIGGERS = {
    ".github/workflows/ci.yml": {"push", "pull_request", "schedule", "workflow_dispatch"},
    ".github/workflows/security.yml": {"push", "pull_request", "schedule", "workflow_dispatch"},
    ".github/workflows/red-test.yml": {"pull_request", "workflow_dispatch"},
    ".github/workflows/dashboard-data.yml": {"workflow_run", "schedule", "workflow_dispatch"},
}


def _permissions_of(text: str) -> object:
    return yaml.safe_load(text).get("permissions", _MISSING)


def _triggers_of(text: str) -> set[str]:
    doc = yaml.safe_load(text)
    on = doc[True] if True in doc else doc.get("on")  # PyYAML reads the key `on` as True
    if isinstance(on, (dict, list)):
        return {str(k) for k in on}
    return {str(on)}


@pytest.mark.parametrize("path", gate.WORKFLOWS_FREE)
def test_drift_a_free_workflow_keeps_its_permissions_and_triggers(path: str) -> None:
    text = (ROOT / path).read_text(encoding="utf-8")
    assert _permissions_of(text) == _FREE_WORKFLOW_PERMISSIONS[path], path
    assert _triggers_of(text) == _FREE_WORKFLOW_TRIGGERS[path], path


def test_the_secrets_environment_permissions_and_trigger_checks_fire_on_synthetic_yaml() -> None:
    for spelling in (
        "a: ${{ secrets['GEMINI_API_KEY'] }}",
        "a: ${{ toJSON(secrets) }}",
        "    secrets: inherit",
        "# a comment naming secrets",
    ):
        assert _secrets_uses(spelling)[1], spelling
    assert _secrets_uses("a: ${{ secrets.X }}") == ({"X"}, [])
    assert _secrets_uses("a: ${{ SECRETS.GEMINI_API_KEY }}")[0] == {"GEMINI_API_KEY"}
    assert _secrets_uses("a: ${{ Secrets['X'] }}")[1], "Secrets['X']"
    assert _paid_words_in("env:\n  K: ${{ SECRETS.GEMINI_API_KEY }}\n") == ["secrets.GEMINI"]
    assert _job_level_uses("jobs:\n  j:\n    uses: './.github/workflows/x.yml'\n") == ["j"]
    assert _job_level_uses("jobs:\n  j:\n    steps:\n      - uses: actions/checkout@v4\n") == []
    assert _job_environments("jobs:\n  j:\n    ? environment\n    : paid-runs\n    steps: []\n") == ["j"]
    assert _job_environments("jobs:\n  j:\n    steps: []\n") == []
    assert _permissions_of("on: push\njobs: {}\n") == _MISSING
    assert _permissions_of("permissions: {}\njobs: {}\n") == {}
    assert _triggers_of("on:\n  push:\n  workflow_run:\n    types: [completed]\njobs: {}\n") == {"push", "workflow_run"}
    assert _triggers_of("on: [push, pull_request_target]\njobs: {}\n") == {"push", "pull_request_target"}
    assert _triggers_of("on: push\njobs: {}\n") == {"push"}


@pytest.mark.parametrize(
    ("text", "word"),
    [
        ("environment: paid-runs\n", "paid-runs"),
        ("jobs:\n  j:\n    environment:\n      name: x\n", "environment:"),
        ("env:\n  K: ${{ secrets.GEMINI_API_KEY }}\n", "secrets.GEMINI"),
        ("env:\n  K: ${{ secrets.OPENAI_API_KEY }}\n", "secrets.OPENAI"),
        ("env:\n  K: ${{ secrets.ANTHROPIC_API_KEY }}\n", "secrets.ANTHROPIC"),
        ("    secrets: inherit\n", "secrets: inherit"),
        ("    uses: ./.github/workflows/osworld-bench.yml\n", "uses: ./.github/workflows/"),
    ],
)
def test_the_paid_word_check_fires_on_each_violation(text: str, word: str) -> None:
    assert word in _paid_words_in(text)


def test_the_secret_pin_and_write_check_fire_on_synthetic_violations() -> None:
    assert _secrets_in("a: ${{ secrets.RUNNER_ADMIN_TOKEN }}") == {"RUNNER_ADMIN_TOKEN"}
    assert _writes({"contents": "write"}, "j") == {("j", "contents")}
    assert _writes("write-all", "j") == {("j", "*")}
    assert _writes({"contents": "read"}, "j") == set()
    doc = yaml.safe_load("jobs:\n  j:\n    permissions:\n      contents: write\n    steps: []\n")
    assert _writes(doc["jobs"]["j"]["permissions"], "j") == {("j", "contents")}


def test_drift_no_paid_workflow_calls_a_free_workflow() -> None:
    for name in _PAID_WORKFLOWS:
        text = (ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8")
        for path in gate.WORKFLOWS_FREE:
            assert f"uses: ./{path}" not in text, (name, path)


def test_workflow_lint_is_a_required_check_and_runs_on_every_pr() -> None:
    """KAN-319: the job exists with the exact name, no path filter, read-only token, a pinned actionlint."""
    ci = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    job = next(j for j in ci["jobs"].values() if j.get("name") == "Workflow lint")
    assert "Workflow lint" in gate.REQUIRED_CHECKS
    assert "if" not in job and "paths" not in ci[True]["pull_request"]
    assert "permissions" not in job and ci["permissions"] == {"contents": "read"}
    steps = job["steps"]
    # The whole job, pinned: any change to a step is a change to this test, which is needs-vickey (KAN-319).
    # shellcheck is pinned and passed explicitly, so a runner without it fails the job instead of skipping the check.
    assert [(s.get("uses"), s.get("run"), s.get("with"), s.get("env")) for s in steps] == [
        (
            "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1",
            None,
            {"persist-credentials": False},
            None,
        ),
        (
            "astral-sh/setup-uv@36300bab3f61b84e19f32b6bd26b7897f3c7e951",
            None,
            {"enable-cache": True, "cache-dependency-glob": "uv.lock"},
            None,
        ),
        (
            None,
            "uvx --from actionlint-py==1.7.12.25 --with shellcheck-py==0.11.0.1 actionlint -shellcheck shellcheck",
            None,
            None,
        ),
    ]
    text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    job_text = text[text.index("  workflow-lint:") : text.index("  typecheck:")]
    for banned in ("continue-on-error", "|| true", "-config-file", "-ignore", "if:"):
        assert banned not in job_text, banned
    assert job.get("continue-on-error") is None and not any("continue-on-error" in s for s in steps)
    config = yaml.safe_load((ROOT / ".github" / "actionlint.yaml").read_text(encoding="utf-8"))
    dry_run = 'input "(dry_run|publish_videos)" is typed as string by reusable workflow .* bool value cannot be assigned'
    assert config == {
        "paths": {
            ".github/workflows/benchmark.yml": {"ignore": [dry_run]},
            ".github/workflows/gate-dryrun.yml": {"ignore": [dry_run]},
            ".github/workflows/osworld-bench.yml": {"ignore": ["string should not be empty"]},
        }
    }


def _pr_job_names() -> tuple[set[str], set[str]]:
    """(every job name in ci.yml, security.yml and red-test.yml with the CodeQL matrix expanded, those that run on a PR)."""
    allnames: set[str] = set()
    on_pr: set[str] = set()
    for wf in ("ci.yml", "security.yml", "red-test.yml"):
        doc = yaml.safe_load((ROOT / ".github" / "workflows" / wf).read_text(encoding="utf-8"))
        for job in doc["jobs"].values():
            name = str(job["name"])
            langs = (job.get("strategy") or {}).get("matrix", {}).get("language")
            names = {name.replace("${{ matrix.language }}", lang) for lang in langs} if langs else {name}
            allnames |= names
            if "if" not in job:  # Only the main report may have a condition.
                on_pr |= names
    return allnames, on_pr


def test_every_required_check_is_a_job_name_in_ci_security_or_red_test() -> None:
    allnames, _ = _pr_job_names()
    assert set(gate.REQUIRED_CHECKS) <= allnames, sorted(set(gate.REQUIRED_CHECKS) - allnames)


# KAN-603: the Run room task jobs run on every PR but are not required checks yet. A failed one still stops the
# gate's merge (it needs every check on the head to be good). Exact names, so no other job slips in here.
_NOT_YET_REQUIRED = {"Run room tasks (${{ matrix.system }})"}
_REPORT_AFTER_THEM = {("ci.yml", "Run room tasks report"): "${{ !cancelled() }}"}


def test_every_pr_job_in_ci_and_security_is_a_required_check() -> None:
    """Every automated check that runs on a PR must be required."""
    _, on_pr = _pr_job_names()
    assert _NOT_YET_REQUIRED <= on_pr and not _NOT_YET_REQUIRED & set(gate.REQUIRED_CHECKS)
    assert on_pr - _NOT_YET_REQUIRED == set(gate.REQUIRED_CHECKS)
    assert "Nightly report" not in on_pr and "Nightly report" not in gate.REQUIRED_CHECKS


def test_no_required_job_has_a_path_filter_or_skipping_condition() -> None:
    """PR-required jobs always run: only the nightly report may have a condition."""
    for wf in ("ci.yml", "security.yml", "red-test.yml"):
        doc = yaml.safe_load((ROOT / ".github" / "workflows" / wf).read_text(encoding="utf-8"))
        for trigger in ("pull_request",):
            assert "paths" not in doc[True][trigger] and "paths-ignore" not in doc[True][trigger], wf
        for job in doc["jobs"].values():
            if job["name"] != "Nightly report":
                assert job.get("if") == _REPORT_AFTER_THEM.get((wf, job["name"])), (wf, job["name"])


def test_the_end_to_end_jobs_run_on_the_pr_and_are_required() -> None:
    doc = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    jobs = {job["name"]: job for job in doc["jobs"].values()}
    for name in (
        "Desktop (Linux container)",
        "Desktop (Windows runner)",
        "Browser end to end (Chromium)",
        "Live server tests",
        "Scripted evals",
    ):
        assert name in gate.REQUIRED_CHECKS, name
        assert "if" not in jobs[name], name


def test_the_playbook_and_pipeline_skill_do_not_dispatch_ci_on_a_pr_branch() -> None:
    """The PR's own run is complete, so a dispatch of the branch only repeats it."""
    for doc in ("docs/local-playbook.md", ".claude/skills/pipeline/SKILL.md"):
        assert "gh workflow run ci.yml --ref <branch>" not in (ROOT / doc).read_text(encoding="utf-8"), doc


# The write grants these workflows already had when KAN-319 made their edits risky: any other write fails the drift test.
_FREE_WORKFLOW_WRITES = {
    ".github/workflows/ci.yml": {("nightly-report", "issues")},  # the nightly failure issue
    ".github/workflows/security.yml": {("codeql", "security-events")},  # CodeQL results
}


def _writes(level: object, where: str) -> set[tuple[str, str]]:
    if level in ("write-all",) or level == "write":
        return {(where, "*")}
    if isinstance(level, dict):
        return {(where, str(k)) for k, v in level.items() if v == "write"}
    return set()


@pytest.mark.parametrize("path", gate.WORKFLOWS_FREE)
def test_drift_a_free_workflow_grants_no_new_write_permission(path: str) -> None:
    """KAN-319: a workflow edit that merges after review must not widen a token to write (workflow or job level).

    Only the grants in _FREE_WORKFLOW_WRITES exist; a new one changes this test, which is needs-vickey.
    """
    doc = yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))
    found = _writes(doc.get("permissions"), "<workflow>")
    for name, job in doc["jobs"].items():
        found |= _writes(job.get("permissions"), name)
    assert found == _FREE_WORKFLOW_WRITES.get(path, set()), (path, found)


def test_no_required_check_job_may_continue_on_error() -> None:
    """A CI job that cannot fail the run is no check (KAN-319)."""
    for wf in ("ci.yml", "security.yml", "red-test.yml"):
        doc = yaml.safe_load((ROOT / ".github" / "workflows" / wf).read_text(encoding="utf-8"))
        for job in doc["jobs"].values():
            if job["name"] != "Nightly report":
                assert "continue-on-error" not in job, (wf, job["name"])
                assert not any("continue-on-error" in step for step in job.get("steps", [])), (wf, job["name"])


def _one_run(sha: str, conclusion: str = "success", jobs: list[dict[str, Any]] | None = None, complete: bool = True) -> dict[str, Any]:
    if jobs is None:
        jobs = [{"id": 1, "name": "Test", "conclusion": "success", "head_sha": sha}]
    return {"head_sha": sha, "conclusion": conclusion, "status": "completed", "jobs_complete": complete, "jobs": jobs}


def _proof_of(runs: dict[str, Any], comments: dict[str, str] | None = None) -> dict[str, Any]:
    return {"runs": runs, "comments": comments or {}, "unreadable": {"runs": {}, "comments": {}}}


def test_sweep_fetches_the_real_check_and_rereads_an_unknown_mergeable_state() -> None:
    run = _sweep_run()
    assert run.index("pr_gate.py fetch-proof") < run.index("pr_gate.py merge-ready")
    assert '--proof "$d/proof.json"' in run
    assert 'if [ "$ms" = unknown ]' in run
    assert 'gh api "repos/$REPO/pulls/$n" > "$d/pr.json.tmp"' in run
    assert "could not be fetched" in run  # a failed fetch still reaches merge-ready


@pytest.mark.parametrize("risk", ["low-risk", "risky"])
@pytest.mark.parametrize(
    "line",
    [
        "Who did what: Plan: Opus · Scan: Haiku x2 · Code: Sonnet x1 · Verify: Opus · Review: Fable 5.2 (pending)",
        "Who did what: Plan: Opus · Scan: Haiku x2 · Code: Sonnet x1 · Integrate: Opus · Verify: Opus (fresh) · Review: Fable 5.2 (pending)",
    ],
    ids=["pr-389", "pr-390"],
)
def test_prs_389_and_390_stay_blocked_with_a_later_pass_comment(risk: str, line: str) -> None:
    """#389 and #390 auto-merged as risky with no Real check and Fable still pending. A later PASS does not clear it."""
    comments = [_codex(), _marker(), _top()]
    ok, why = _ready(pr=_pr(body=line, labels=[{"name": risk}]), risk=risk, comments=comments)
    assert not ok
    assert gate.REAL_CHECK_REASON in why and gate.PENDING_STEP_REASON in why


def test_a_dirty_branch_is_refused_with_no_new_argument() -> None:
    """main's merge_ready ignores mergeable_state and returns ready. The assertion fails there."""
    pr = _pr(mergeable_state="dirty")
    ok, why = gate.merge_ready(pr, GOOD_CHECKS, [_codex(), _marker()], risk="low-risk", status=GOOD_STATUS)
    assert not ok and any("mergeable_state dirty" in w for w in why), why


def test_a_commit_url_is_refused_with_no_fetched_proof() -> None:
    """main's merge_ready treats any link as a Real check and returns ready. The assertion fails there."""
    sha = "e" * 40
    pr = _pr(body=f"Real check: https://github.com/o/r/commit/{sha} only")
    ok, why = gate.merge_ready(pr, GOOD_CHECKS, [_codex(), _marker()], risk="low-risk", status=GOOD_STATUS)
    assert not ok and any(f"links a commit ({sha})" in w for w in why), why


def test_a_commit_url_is_not_a_real_check_of_the_head() -> None:
    """#434 linked commit 34575f0, and its Codex review was for an older SHA than the head."""
    sha = "c" * 40
    body = f"Real check: https://github.com/o/r/commit/{sha} replayed the introducing blob"
    ok, why = _ready(pr=_pr(body=body), proof=None)
    assert not ok
    assert any(f"links a commit ({sha})" in w for w in why), why
    assert gate.PROOF_UNREAD_REASON not in why  # a commit URL needs no fetch
    head = "1f9c66533591624af02453c0775227bf3d4d1b72"
    older = "44a2e11dae87ce69b0523ab48f71fb71b29ce0c1"
    pr = _pr(body=body, head={"sha": head, "repo": {"full_name": "o/r"}})
    ok, why = _ready(pr=pr, comments=[_codex(sha=older), _marker(sha=head)], proof=None)
    assert not ok
    assert any("links a commit" in w for w in why), why
    assert any("Codex review is for another commit" in w for w in why), why


def test_a_stale_run_blocks_even_when_the_line_also_links_the_head() -> None:
    """#431's line links a replay comment, run 46951767591 of an older SHA, and the head's own CI run."""
    head = "db7b943eedcd5d5a231f959a67cda3cd55de9b4c"
    older = "249370d24afd23ea14b87e11a8fcafa03f8e311f"
    body = (
        "Real check: https://github.com/o/r/pull/431#issuecomment-7356005336 replay "
        "https://github.com/o/r/actions/runs/46951767591 on 249370d and "
        "https://github.com/o/r/actions/runs/46954764018 on the head"
    )
    stale_jobs = [
        {"id": 101, "name": "Lint", "conclusion": "success", "head_sha": older},
        {"id": 102, "name": "Test", "conclusion": "success", "head_sha": older},
    ]
    proof = _proof_of({"46951767591": _one_run(older, jobs=stale_jobs), "46954764018": _one_run(head)})
    comments = [
        _codex(sha=head),
        _marker(sha=head),
        {"id": 7356005336, "user": {"login": "someone", "type": "User"}, "author_association": "OWNER",
         "body": "replay on 60a3200. run 46617283020 was on main"},
    ]
    pr = _pr(body=body, head={"sha": head, "repo": {"full_name": "o/r"}})
    ok, why = _ready(pr=pr, comments=comments, proof=proof)
    assert not ok
    assert any("46951767591" in w and older in w for w in why), why
    assert sum("46951767591" in w for w in why) == 1  # one line, not one per job of that same commit


def test_a_comment_that_embeds_only_older_runs_does_not_count() -> None:
    """#429's comment embeds a failed job in a cancelled run and a green job, both of older SHAs."""
    head = "cf1002dde74b7269c98c2b0001d75d112488b008"
    failed_sha = "b46660dbafb4403b6e9881f7fae57d8f952a09f9"
    passed_sha = "857f86ea0fd1cf22bb8e4b7d5fd57429e7cf5929"
    body = "Real check: https://github.com/o/r/pull/429#issuecomment-7346106023 replays seventy PRs"
    comment = (
        "lint failed (https://github.com/o/r/actions/runs/46873845414/job/143434752596) "
        "and passed (https://github.com/o/r/actions/runs/46876781991/job/143444955498)"
    )
    proof = _proof_of({
        "46873845414": _one_run(failed_sha, "cancelled", [{
            "id": 143434752596, "name": "Workflow lint", "conclusion": "failure", "head_sha": failed_sha,
        }]),
        "46876781991": _one_run(passed_sha, jobs=[{
            "id": 143444955498, "name": "Workflow lint", "conclusion": "success", "head_sha": passed_sha,
        }]),
    })
    comments = [
        _codex(sha=head), _marker(sha=head),
        {"id": 7346106023, "user": {"login": "someone", "type": "User"}, "author_association": "OWNER", "body": comment},
    ]
    pr = _pr(body=body, head={"sha": head, "repo": {"full_name": "o/r"}})
    ok, why = _ready(pr=pr, comments=comments, proof=proof)
    assert not ok
    text = "\n".join(why)
    assert "143434752596" in text and "failure" in text
    assert passed_sha in text


def test_a_failed_job_in_a_cancelled_run_does_not_count() -> None:
    job = {"id": 9, "name": "Workflow lint", "conclusion": "failure", "head_sha": HEAD}
    proof = _proof_of({"5": _one_run(HEAD, "cancelled", [job])})
    ok, why = _ready(pr=_pr(body="Real check: https://github.com/o/r/actions/runs/5/job/9 broke"), proof=proof)
    assert not ok and any("job 9 (Workflow lint) conclusion is failure" in w for w in why), why
    ok, why = _ready(pr=_pr(body="Real check: https://github.com/o/r/actions/runs/5 broke"), proof=proof)
    assert not ok
    assert any("run 5 was cancelled and job Workflow lint (9) conclusion is failure" in w for w in why), why


def test_a_successful_job_in_a_cancelled_run_counts() -> None:
    """The linked job is the proof. A cancelled sibling must not hide a green job, or a good run never merges."""
    job = {"id": 9, "name": "Browser end to end (Chromium)", "conclusion": "success", "head_sha": HEAD}
    proof = _proof_of({"5": _one_run(HEAD, "cancelled", [job], complete=False)})
    body = "Real check: https://github.com/o/r/actions/runs/5/job/9 passed"
    assert _ready(pr=_pr(body=body), proof=proof) == (True, ["all gates passed"])


@pytest.mark.parametrize("risk", ["low-risk", "risky"])
def test_dirty_blocks_low_risk_and_risky(risk: str) -> None:
    pr = _pr(labels=[{"name": risk}], mergeable_state="dirty")
    ok, why = _ready(pr=pr, risk=risk, comments=[_codex(), _marker(), _top()])
    assert why == ["branch conflicts with main (mergeable_state dirty)"]
    assert not ok


@pytest.mark.parametrize("state", [None, "unknown"])
def test_unknown_mergeable_state_fails_closed(state: str | None) -> None:
    pr = _pr(mergeable_state=state)
    ok, why = _ready(pr=pr)
    assert not ok and any("mergeable state was not read" in w for w in why), why


def test_a_missing_mergeable_state_fails_closed() -> None:
    pr = _pr()
    del pr["mergeable_state"]
    ok, why = _ready(pr=pr)
    assert not ok and any("mergeable state was not read (missing)" in w for w in why), why


def test_a_branch_behind_main_is_not_ready() -> None:
    assert _ready(pr=_pr(mergeable_state="behind")) == (False, ["branch is behind main (mergeable_state behind)"])


def test_sweep_records_a_new_head_sha_before_the_behind_note() -> None:
    """The behind note and the dispatch token wait for a different 40-hex head. This path never merges."""
    run = _sweep_run()
    behind = run.split('[ "$ms" = "behind" ]', 1)[1].split('if [ "$verdict" = no-real-check ]', 1)[0]
    record = 'updated="${updated:+$updated }$n:$new_sha:$base_sha:$branch"'
    assert "gh pr merge" not in behind
    assert 'expected_head_sha="$sha"' in behind
    assert behind.index('"$(pause_state)"') < behind.index("update-branch")
    assert behind.index("update-branch") < behind.index("sleep 5")
    assert "-lt 24" in behind
    guard = behind.index('if [ -n "$new_sha" ]')
    assert behind.index("^[0-9a-f]{40}$") < behind.index('new_sha="$got"') < guard
    assert behind.index("within 120s") < guard
    assert behind.index("head did not move") < guard
    # The wait can outlast a pause. Record the dispatch before that check (the exit trap writes it).
    # The behind note comes after, so a pause posts no note and this path never merges.
    after = behind[guard:]
    assert '"$(pause_state)"' in after
    assert after.index(record) < after.index('"$(pause_state)"') < after.index("<!-- operon-gate-behind:") < after.index("gh pr comment")
    assert behind.count("gh pr comment") == 1
    assert behind.count(record) == 1
    assert "continue" in behind
    assert ".head.ref" in behind and ".base.sha" in behind
    assert '^[A-Za-z0-9._/-]+$' in behind


def test_an_updated_branch_dispatches_the_free_checks() -> None:
    """actions: write stays off the sweep. Only ci, security and red-test run, and the ref is the branch."""
    jobs = _wf()["jobs"]
    sweep = jobs["sweep"]
    assert sweep["permissions"]["actions"] == "read"
    step = next(s for s in sweep["steps"] if s.get("id") == "check")
    assert sweep["outputs"]["updated"] == "${{ steps.%s.outputs.updated }}" % step["id"]
    job = jobs["start-updated-checks"]
    assert job["name"] == "Start checks on the updated head"
    assert job["permissions"] == {"actions": "write", "contents": "read"}
    assert job["needs"] == "sweep"
    assert job["timeout-minutes"] == 5
    assert job["if"] == "always() && needs.sweep.outputs.updated != ''"
    assert not any("uses" in s for s in job["steps"])
    run = next(s["run"] for s in job["steps"] if "run" in s)
    assert '--ref "$sha"' not in run
    assert 'gh workflow run ci.yml --repo "$REPO" --ref "$branch"' in run
    assert 'gh workflow run security.yml --repo "$REPO" --ref "$branch" -f "base=$base" -f "head=$sha"' in run
    assert 'gh workflow run red-test.yml --repo "$REPO" --ref "$branch" -f "pr=$n"' in run
    for banned in ("benchmark.yml", "grounding.yml", "osworld-bench.yml", "mind2web.yml", "webarena.yml", "webgames.yml",
                   "osworld-v2-bench.yml", "waa-bench.yml", "osworld-vm-start.yml", "osworld-vm-stop.yml",
                   "osworld-full-bench.yml", "sanity.yml", "run-room-live.yml", "vpi-bench.yml"):
        assert banned not in run, banned
    assert run.index("^[0-9]+:[0-9a-f]{40}:[0-9a-f]{40}:[A-Za-z0-9._/-]+$") < run.index("gh workflow run")
    for needle in ("-*", "/*", "*..*"):
        assert needle in run, needle
    assert "${{" not in run
    sec = yaml.safe_load((ROOT / ".github" / "workflows" / "security.yml").read_text(encoding="utf-8"))
    inputs = sec[True]["workflow_dispatch"]["inputs"]
    assert inputs["base"]["required"] is False and inputs["base"]["default"] == ""
    assert inputs["head"]["required"] is False and inputs["head"]["default"] == ""
    scan = next(s["run"] for s in sec["jobs"]["gitleaks"]["steps"] if s.get("name") == "Scan")
    assert 'pull_request) opts="--no-merges $BASE..$HEAD_SHA"' in scan
    assert 'schedule|workflow_dispatch) opts="--all"' in scan
    assert scan.index("^[0-9a-f]{40}$") < scan.index("--no-merges $INPUT_BASE..$INPUT_HEAD")
    assert "git fetch" in scan


def test_red_test_workflow_dispatch_keeps_the_job_unconditional() -> None:
    text = (ROOT / ".github" / "workflows" / "red-test.yml").read_text(encoding="utf-8")
    doc = yaml.safe_load(text)
    on = doc[True]
    assert "workflow_dispatch" in on and "pull_request" in on
    assert on["workflow_dispatch"]["inputs"]["pr"]["required"] is True
    job = doc["jobs"]["red-test"]
    assert "if" not in job
    assert "refs/pull/" in text and "^[1-9][0-9]{0,6}$" in text
    checkout = next(s for s in job["steps"] if "checkout" in s.get("uses", ""))
    assert checkout["with"]["persist-credentials"] is False
    assert checkout["with"]["ref"] == "${{ steps.pr.outputs.ref }}"
    choose = next(s["run"] for s in job["steps"] if s.get("id") == "pr")
    dispatch, pull = choose.split("else", 1)
    assert "refs/pull/" in dispatch
    assert "GITHUB_SHA" in pull
    assert "GITHUB_REF" not in pull
    group = doc["concurrency"]["group"]
    assert "inputs.pr" in group and "github.event.pull_request.number" in group


def test_sweep_updates_a_behind_branch_once_per_head_and_does_not_merge_it() -> None:
    run = _sweep_run()
    assert "update-branch" in run
    assert 'expected_head_sha="$sha"' in run
    assert "operon-gate-behind: $sha" in run
    behind = run.split('[ "$ms" = "behind" ]', 1)[1].split('if [ "$verdict" = no-real-check ]', 1)[0]
    assert "github-actions[bot]" in behind and "contains($m)" in behind
    assert behind.index('"$(pause_state)"') < behind.index("update-branch")
    assert "continue" in behind
    assert "gh pr merge" not in behind


@pytest.mark.parametrize("state", ["clean", "unstable", "blocked", "draft", "has_hooks"])
def test_settled_mergeable_states_are_not_behind_or_dirty(state: str) -> None:
    assert gate.mergeable_problem({"mergeable_state": state}) is None


def test_a_prose_comment_alone_is_not_a_run_of_the_head() -> None:
    body = "Real check: https://github.com/o/r/pull/428#issuecomment-7344155100 (the replay)"
    comments = [_codex(), _marker(), {
        "id": 7344155100, "user": {"login": "someone", "type": "User"}, "author_association": "OWNER",
        "body": "local replay, no actions URL",
    }]
    ok, why = _ready(pr=_pr(body=body), comments=comments, proof=_proof_of({}))
    assert not ok and gate.NO_PROOF_REASON in why


def test_a_job_log_fragment_is_still_that_job() -> None:
    """A link to a log step names the same job. The fragment and a query must not hide it."""
    body = "Real check: https://github.com/o/r/actions/runs/1/job/10?pr=7#step:3:1 showed the typing"
    assert _ready(pr=_pr(body=body)) == (True, ["all gates passed"])


def test_a_job_from_an_earlier_attempt_still_counts() -> None:
    """A rerun keeps the head and drops the old job id from the latest list. The linked id is still the proof."""
    latest = _one_run(HEAD, jobs=[{"id": 99, "name": "Browser end to end (Chromium)", "conclusion": "failure", "head_sha": HEAD}])
    proof = _proof_of({"1": latest})
    proof["linked_jobs"] = {
        "10": {"id": 10, "name": "Browser end to end (Chromium)", "conclusion": "success", "head_sha": HEAD, "status": "completed", "run_id": "1"},
    }
    body = "Real check: https://github.com/o/r/actions/runs/1/job/10#step:3:1 passed"
    assert _ready(pr=_pr(body=body), proof=proof) == (True, ["all gates passed"])
    proof["linked_jobs"]["10"]["run_id"] = "2"
    ok, why = _ready(pr=_pr(body=body), proof=proof)
    assert not ok and any("belongs to run 2, not 1" in w for w in why), why


@pytest.mark.parametrize("bad", [1, None, True, "", "0", "01", ["1"]])
def test_a_linked_job_with_an_unreadable_run_id_does_not_count(bad: object) -> None:
    """The run-id check fails closed: a stored run_id that is not a positive-int string is not proof (KAN-345)."""
    proof = _proof_of({"1": _one_run(HEAD)})
    proof["linked_jobs"] = {
        "10": {"id": 10, "name": "Browser end to end (Chromium)", "conclusion": "success", "head_sha": HEAD, "status": "completed", "run_id": bad},
    }
    body = "Real check: https://github.com/o/r/actions/runs/1/job/10 passed"
    ok, why = _ready(pr=_pr(body=body), proof=proof)
    assert not ok and any("no readable run id" in w for w in why), why


def _two_marker_comment(first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any]:
    body = "".join(
        "<!-- codex-review-state:v1 " + json.dumps({"code_review": {"commit_sha": HEAD, **state}}) + " -->\n"
        for state in (first, second)
    )
    return {"user": {"login": gate.CODEX_BOT}, "author_association": "NONE", "body": body}


_CLEAN = {"status": "completed", "has_unresolved_findings": False}
_FINDINGS = {"status": "completed", "has_unresolved_findings": True}
_RUNNING = {"status": "in_progress", "has_unresolved_findings": False}


def test_two_codex_markers_in_one_comment_clean_then_findings_is_not_clean() -> None:
    """Chosen: fail closed. Findings anywhere in one comment for the head hold the gate, whichever comes first."""
    ok, why = _ready(comments=[_two_marker_comment(_CLEAN, _FINDINGS)])
    assert not ok and any("unresolved" in w for w in why), why


def test_two_codex_markers_in_one_comment_findings_then_clean_is_not_clean() -> None:
    ok, why = _ready(comments=[_two_marker_comment(_FINDINGS, _CLEAN)])
    assert not ok and any("unresolved" in w for w in why), why


def test_two_codex_markers_in_one_comment_clean_then_in_progress_is_not_clean() -> None:
    assert not _ready(comments=[_two_marker_comment(_CLEAN, _RUNNING)])[0]
    assert not _ready(comments=[_two_marker_comment(_RUNNING, _CLEAN)])[0]


def test_two_agreeing_codex_markers_in_one_comment_are_still_clean() -> None:
    assert _ready(comments=[_two_marker_comment(_CLEAN, _CLEAN)]) == (True, ["all gates passed"])


def test_fetch_proof_reads_the_linked_job_by_id() -> None:
    calls: list[str] = []

    def fetch(endpoint: str) -> dict[str, Any] | None:
        calls.append(endpoint)
        if endpoint == "repos/o/r/actions/jobs/10":
            return {"id": 10, "run_id": 1, "name": "Browser end to end (Chromium)", "conclusion": "success", "head_sha": HEAD, "status": "completed"}
        if endpoint.endswith("/jobs?per_page=100"):
            return {"total_count": 1, "jobs": [{"id": 99, "name": "Browser end to end (Chromium)", "conclusion": "failure", "head_sha": HEAD}]}
        return {"head_sha": HEAD, "conclusion": "success", "status": "completed"}

    body = "Real check: https://github.com/o/r/actions/runs/1/job/10#step:3:1 passed"
    proof = gate.fetch_proof(_pr(body=body), [], fetch=fetch)
    assert "repos/o/r/actions/jobs/10" in calls
    assert proof["linked_jobs"]["10"]["run_id"] == "1"
    assert _ready(pr=_pr(body=body), proof=proof) == (True, ["all gates passed"])


def test_a_markdown_job_link_of_the_head_is_ready() -> None:
    body = "Real check: [Browser end to end](https://github.com/o/r/actions/runs/1/job/10) typed the text"
    assert _ready(pr=_pr(body=body)) == (True, ["all gates passed"])


def test_a_prose_comment_beside_a_job_of_the_head_is_ready() -> None:
    """#432 links the head's job and a comment that only holds the log. The job is the proof."""
    body = (
        "Real check: [CI](https://github.com/o/r/actions/runs/1/job/10) and the "
        "[log](https://github.com/o/r/pull/7#issuecomment-4)"
    )
    comments = [_codex(), _marker(), {
        "id": 4, "user": {"login": "someone", "type": "User"}, "author_association": "OWNER",
        "body": "mutation output, no url",
    }]
    assert _ready(pr=_pr(body=body), comments=comments) == (True, ["all gates passed"])


def test_an_unreadable_run_fails_closed() -> None:
    proof = {"runs": {}, "comments": {}, "unreadable": {"runs": {"1": "not read"}, "comments": {}}}
    ok, why = _ready(proof=proof)
    assert not ok and any("real check run 1 could not be read" in w for w in why), why


def test_missing_proof_fails_closed() -> None:
    ok, why = _ready(proof=None)
    assert not ok and gate.PROOF_UNREAD_REASON in why


def test_a_real_check_link_in_another_repo_does_not_count() -> None:
    ok, why = _ready(pr=_pr(body="Real check: https://github.com/evil/repo/actions/runs/1"))
    assert not ok and any("evil/repo" in w for w in why), why


def test_a_run_whose_job_list_was_cut_short_fails_closed() -> None:
    ok, why = _ready(proof=_proof_of({"1": _one_run(HEAD, complete=False)}))
    assert not ok and any("jobs were not read" in w for w in why), why


def test_fetch_proof_uses_only_parsed_ids() -> None:
    calls: list[str] = []

    def fetch(endpoint: str) -> dict[str, Any] | None:
        calls.append(endpoint)
        if endpoint.endswith("/jobs?per_page=100"):
            return {"total_count": 1, "jobs": [{"id": 10, "name": "T", "conclusion": "success", "head_sha": HEAD}]}
        if "/comments/" in endpoint:
            return {"body": "embedded https://github.com/o/r/actions/runs/2 and a commit is just text"}
        return {"head_sha": HEAD, "conclusion": "success", "status": "completed"}

    body = (
        "Real check: https://github.com/o/r/commit/" + "d" * 40
        + " https://github.com/o/r/actions/runs/1 https://github.com/o/r/pull/7#issuecomment-99"
    )
    proof = gate.fetch_proof(_pr(body=body), [], fetch=fetch)
    assert "repos/o/r/actions/runs/1" in calls
    assert "repos/o/r/actions/runs/1/jobs?per_page=100" in calls
    assert "repos/o/r/issues/comments/99" in calls
    assert "repos/o/r/actions/runs/2" in calls
    assert all("/commit/" not in c for c in calls)
    assert proof["runs"]["1"]["jobs_complete"] is True
    assert proof["runs"]["2"]["head_sha"] == HEAD


def test_fetch_proof_records_a_failed_read_and_a_short_job_list() -> None:
    def fetch(endpoint: str) -> dict[str, Any] | None:
        if endpoint.endswith("/jobs?per_page=100"):
            return {"total_count": 5, "jobs": [{"id": 1, "name": "T", "conclusion": "success", "head_sha": HEAD}]}
        if endpoint.endswith("/runs/3"):
            return {"head_sha": HEAD, "conclusion": "success", "status": "completed"}
        return None

    body = "Real check: https://github.com/o/r/actions/runs/1 and https://github.com/o/r/actions/runs/3"
    proof = gate.fetch_proof(_pr(body=body), [], fetch=fetch)
    assert "1" in proof["unreadable"]["runs"]
    assert proof["runs"]["3"]["jobs_complete"] is False


def test_fetch_proof_reuses_a_comment_it_already_has() -> None:
    calls: list[str] = []

    def fetch(endpoint: str) -> dict[str, Any]:
        calls.append(endpoint)
        if endpoint.endswith("/jobs?per_page=100"):
            return {"total_count": 0, "jobs": []}
        return {"head_sha": HEAD, "conclusion": "success", "status": "completed"}

    body = "Real check: https://github.com/o/r/pull/7#issuecomment-5"
    proof = gate.fetch_proof(_pr(body=body), [{"id": 5, "body": "https://github.com/o/r/actions/runs/8"}], fetch=fetch)
    assert not any("comments/5" in c for c in calls)
    assert "repos/o/r/actions/runs/8" in calls
    assert proof["comments"]["5"].startswith("https://github.com/o/r/actions/runs/8")


def _proof_at(sha: str) -> dict[str, Any]:
    run = GOOD_PROOF["runs"]["1"]
    job = dict(run["jobs"][0])
    job["head_sha"] = sha
    return {"runs": {"1": {**run, "head_sha": sha, "jobs": [job]}}, "comments": {}, "unreadable": {}}


def _git(repo: Path, *args: str) -> str:
    out = subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True)
    return out.stdout.strip()


def _init_repo(tmp_path: Path, *, disable_autocrlf: bool = True) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    # Configure the disposable repo in one write instead of spawning Git for each setting.
    with (repo / ".git" / "config").open("a", encoding="utf-8") as config:
        config.write("\n[user]\nemail = t@example.com\nname = Test\n[commit]\ngpgsign = false\n")
        if disable_autocrlf:
            config.write("[core]\nautocrlf = false\n")
    return repo


def _pr_side_repo(tmp_path: Path, kind: str) -> tuple[Path, str, str]:
    """A tiny git repo. ``kind`` is ``merge`` (main merged in), ``file`` (a later PR edit) or ``revert``."""
    repo = _init_repo(tmp_path, disable_autocrlf=False)
    g = partial(_git, repo)
    (repo / "pr.txt").write_text("p0\n", encoding="utf-8")
    (repo / "main.txt").write_text("m0\n", encoding="utf-8")
    g("add", "pr.txt", "main.txt")
    g("commit", "-m", "base")
    g("checkout", "-b", "pr")
    (repo / "pr.txt").write_text("p1\n", encoding="utf-8")
    g("add", "pr.txt")
    g("commit", "-m", "pr change")
    reviewed = g("rev-parse", "HEAD")
    if kind in ("file", "revert"):
        (repo / "pr.txt").write_text("p2\n", encoding="utf-8")
        g("add", "pr.txt")
        g("commit", "-m", "pr again")
        if kind == "revert":
            (repo / "pr.txt").write_text("p1\n", encoding="utf-8")
            g("add", "pr.txt")
            g("commit", "-m", "revert pr")
    else:
        g("checkout", "main")
        (repo / "main.txt").write_text("m1\n", encoding="utf-8")
        g("add", "main.txt")
        g("commit", "-m", "main moves")
        g("checkout", "pr")
        g("merge", "--no-ff", "main", "-m", "merge main")
    return repo, reviewed, g("rev-parse", "HEAD")


def _at(
    head: str, reviewed: str, carry: Any, comments: list[dict[str, Any]], notes: list[str]
) -> tuple[bool, list[str]]:
    pr = _pr(head={"sha": head, "repo": {"full_name": "o/r"}})
    checks = [c for c in GOOD_CHECKS if c.get("name") != gate.VERIFIER_CHECK]
    checks.append(_run(gate.VERIFIER_CHECK, sha=head))
    return gate.merge_ready(
        pr,
        checks,
        comments,
        risk="low-risk",
        status=GOOD_STATUS,
        proof=_proof_at(reviewed),
        carry=carry,
        notes=notes,
    )


def test_codex_review_carries_when_only_main_was_merged(tmp_path: Path) -> None:
    repo, reviewed, head = _pr_side_repo(tmp_path, "merge")
    carry = gate.git_carry_steps(repo, reviewed, head)
    assert carry is not None
    reviewed_diff, steps = carry
    assert len(steps) == 1 and steps[0][0] == head
    assert steps[0][1] == reviewed_diff
    assert "pr.txt" in reviewed_diff and reviewed_diff.strip()
    notes: list[str] = []
    assert _at(head, reviewed, carry, [_codex(sha=reviewed)], notes) == (True, ["all gates passed"])
    assert notes == [f"{gate.CARRY_NOTE_PREFIX}{reviewed}"]


def test_codex_review_does_not_carry_when_a_pr_file_changed(tmp_path: Path) -> None:
    repo, reviewed, head = _pr_side_repo(tmp_path, "file")
    assert gate.git_carry_steps(repo, reviewed, head) is None
    notes: list[str] = []
    ok, why = _at(head, reviewed, None, [_codex(sha=reviewed)], notes)
    assert not ok
    assert any("another commit" in w for w in why)
    assert any("not the head" in w for w in why)
    assert notes == []
    assert all("carried over" not in w for w in why)


def test_codex_review_does_not_carry_when_findings_are_unresolved(tmp_path: Path) -> None:
    repo, reviewed, head = _pr_side_repo(tmp_path, "merge")
    carry = gate.git_carry_steps(repo, reviewed, head)
    assert carry is not None and carry[1][0][1] == carry[0]
    notes: list[str] = []
    ok, why = _at(head, reviewed, carry, [_codex(sha=reviewed, unresolved=True)], notes)
    assert not ok and any("unresolved" in w for w in why)
    assert notes == [] and all("carried over" not in w for w in why)
    notes = []
    ok, why = _at(head, reviewed, carry, [_codex(sha=reviewed, status="in_progress")], notes)
    assert not ok and any("another commit" in w for w in why) and notes == []


def test_codex_review_does_not_carry_when_a_change_was_reverted(tmp_path: Path) -> None:
    """The final tree matches the review, but a commit in between changed the PR and then undid it."""
    repo, reviewed, head = _pr_side_repo(tmp_path, "revert")
    assert gate._norm_diff(_raw_three_dot(repo, reviewed)) == gate._norm_diff(_raw_three_dot(repo, head))
    assert gate.git_carry_steps(repo, reviewed, head) is None
    notes: list[str] = []
    ok, why = _at(head, reviewed, None, [_codex(sha=reviewed)], notes)
    assert not ok and any("another commit" in w for w in why) and notes == []


def test_api_carry_walks_the_first_parent_and_refuses_a_capped_file_list() -> None:
    reviewed, head, mid = "b" * 40, "c" * 40, "d" * 40
    diff = "diff --git a/pr.txt b/pr.txt\n+p1\n"

    def fetch_json(endpoint: str) -> dict[str, Any] | None:
        if endpoint.endswith(f"/commits/{head}"):
            return {"sha": head, "parents": [{"sha": reviewed}, {"sha": "e" * 40}], "files": []}
        if endpoint.endswith("...main"):
            return {"status": "ahead", "files": []}
        if "/compare/main..." in endpoint:
            return {"files": [{"filename": "pr.txt"}]}
        return None

    def fetch_text(endpoint: str, accept: str) -> str | None:
        assert accept == "application/vnd.github.diff"
        assert "/compare/main..." in endpoint
        return diff

    got = gate.api_carry_steps("o/r", reviewed, head, fetch_json=fetch_json, fetch_text=fetch_text)
    assert got == (diff, ((head, diff),))
    assert gate.api_carry_steps("not a repo", reviewed, head, fetch_json=fetch_json, fetch_text=fetch_text) is None

    def capped(endpoint: str) -> dict[str, Any] | None:
        if endpoint.endswith(f"/commits/{head}"):
            return {"sha": head, "parents": [{"sha": reviewed}]}
        return {"files": [{}] * 300}

    assert gate.api_carry_steps("o/r", reviewed, head, fetch_json=capped, fetch_text=fetch_text) is None

    def via_other_parent(endpoint: str) -> dict[str, Any] | None:
        if endpoint.endswith(f"/commits/{head}"):
            return {"sha": head, "parents": [{"sha": mid}, {"sha": reviewed}]}
        if endpoint.endswith(f"/commits/{mid}"):
            return {"sha": mid, "parents": [{"sha": "e" * 40}]}
        return {"files": []}

    assert gate.api_carry_steps("o/r", reviewed, head, fetch_json=via_other_parent, fetch_text=fetch_text) is None

    moved = "diff --git a/f.py b/f.py\n@@ -10,3 +10,3 @@\n def admin_page():\n-    require_auth = True\n+    require_auth = False\n"
    original = "diff --git a/f.py b/f.py\n@@ -1,3 +1,3 @@\n def public_page():\n-    require_auth = True\n+    require_auth = False\n"

    def moved_text(endpoint: str, accept: str) -> str | None:
        assert accept == "application/vnd.github.diff"
        if endpoint.endswith(reviewed):
            return original
        if endpoint.endswith(head):
            return moved
        return None

    def commit_response(endpoint: str, *, path: str, files: list[dict[str, str]], merge: bool = True) -> dict[str, Any] | None:
        if endpoint.endswith(f"/commits/{head}"):
            parents = [{"sha": reviewed}]
            if merge:
                parents.append({"sha": "e" * 40})
            return {"sha": head, "parents": parents, "files": files}
        if merge and endpoint.endswith("...main"):
            return {"status": "ahead"}
        if "/compare/main..." in endpoint:
            return {"files": [{"filename": path}]}
        return None

    edit = {"filename": "f.py", "status": "modified", "patch": "@@ -1 +1 @@\n-    require_auth = True\n+    require_auth = False\n"}
    plain_commit = partial(commit_response, path="f.py", files=[edit], merge=False)
    retouching_merge = partial(commit_response, path="f.py", files=[edit])
    assert gate.api_carry_steps("o/r", reviewed, head, fetch_json=plain_commit, fetch_text=moved_text) is None
    assert gate.api_carry_steps("o/r", reviewed, head, fetch_json=retouching_merge, fetch_text=moved_text) is None

    same = "diff --git a/a.py b/a.py\n@@ -1 +1 @@\n-flag = True\n+flag = False\n"
    blank = "diff --git a/a.py b/a.py\n@@ -1,2 +1,3 @@\n keep\n+\n end\n"

    other_file = partial(commit_response, path="a.py", files=[
        {"filename": "b.py", "status": "modified", "patch": "@@ -1 +1 @@\n-flag = True\n+flag = False\n"},
        {"filename": "notes.txt", "status": "modified", "patch": "@@ -1 +1,2 @@\n keep\n+\n"},
    ])
    same_file_blank = partial(commit_response, path="a.py", files=[
        {"filename": "a.py", "status": "modified", "patch": "@@ -8 +8,2 @@\n x\n+\n"},
    ])

    def diff_text(endpoint: str, accept: str, *, body: str) -> str:
        assert accept == "application/vnd.github.diff"
        return body

    blank_text = partial(diff_text, body=blank)
    for fetch_diff in (partial(diff_text, body=same), blank_text):
        got = gate.api_carry_steps("o/r", reviewed, head, fetch_json=other_file, fetch_text=fetch_diff)
        assert got is not None and got[0] == got[1][0][1]

    assert gate.api_carry_steps("o/r", reviewed, head, fetch_json=same_file_blank, fetch_text=blank_text) is None


def test_cli_reports_a_carried_review(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    repo, reviewed, head = _pr_side_repo(tmp_path, "merge")
    carry = gate.git_carry_steps(repo, reviewed, head)
    assert carry is not None
    monkeypatch.setattr(gate, "api_carry_steps", lambda *args, **kwargs: carry)

    def w(name: str, data: Any) -> str:
        f = tmp_path / name
        f.write_text(json.dumps(data), encoding="utf-8")
        return str(f)

    pr = _pr(head={"sha": head, "repo": {"full_name": "o/r"}})
    checks = [c for c in GOOD_CHECKS if c.get("name") != gate.VERIFIER_CHECK]
    checks.append(_run(gate.VERIFIER_CHECK, sha=head))
    argv = [
        "merge-ready",
        "--pr", w("pr.json", pr),
        "--files", w("files.json", [{"filename": "docs/a.md"}]),
        "--checks", w("checks.json", checks),
        "--comments", w("comments.json", [_codex(sha=reviewed)]),
        "--status", w("status.json", GOOD_STATUS),
        "--proof", w("proof.json", _proof_at(reviewed)),
    ]
    assert gate.main(argv) == 0
    out = capsys.readouterr()
    assert out.out.strip() == "ready"
    assert f"{gate.CARRY_NOTE_PREFIX}{reviewed}" in out.err


def test_sweep_posts_a_carry_note_once_per_head_on_the_ready_path() -> None:
    run = _sweep_run()
    loop = run.split("while read -r n", 1)[1]
    ready = loop.split('[ "$verdict" = ready ] || continue', 1)[1]
    assert ready.index('"$(pause_state)"') < ready.index("operon-gate-carry") < ready.index("gh pr merge")
    no_real = loop.split('[ "$verdict" = no-real-check ]', 1)[1].split('[ "$verdict" = ready ] || continue', 1)[0]
    assert "operon-gate-carry" not in no_real
    assert "github-actions[bot]" in ready and "--body-file" in ready
    assert "operon-gate-carry: $sha" in run
    assert gate.CARRY_NOTE_PREFIX in run


def _raw_three_dot(repo: Path, sha: str) -> str:
    """The same diff ``git_carry_steps`` reads, before ``_norm_diff``."""
    base = _git(repo, "merge-base", "main", sha)
    out = subprocess.run(
        ["git", "-C", str(repo), "-c", "core.autocrlf=false", "diff", "--no-color", "--no-ext-diff", "--no-renames", base, sha],
        check=True,
        capture_output=True,
        text=True,
    )
    return out.stdout


def _shifted_hunk_repo(tmp_path: Path, *, alter: bool) -> tuple[Path, str, str]:
    """The #456 shape. The PR edits line 249 of CLAUDE.md and line 336 of translation.py.

    Three lines of context put those hunks at ``@@ -246`` and ``@@ -333``. Main then inserts 9 lines
    above the CLAUDE.md edit and 3 above the translation.py edit, and rewrites a context line in each,
    so the hunks move to ``@@ -255`` and ``@@ -336``. ``alter`` also changes the PR's own added line.
    """
    repo = _init_repo(tmp_path)
    g = partial(_git, repo)
    (repo / "CLAUDE.md").write_text("".join(f"line {i}\n" for i in range(1, 401)), encoding="utf-8")
    (repo / "translation.py").write_text("".join(f"t {i}\n" for i in range(1, 401)), encoding="utf-8")
    g("add", "CLAUDE.md", "translation.py")
    g("commit", "-m", "base")
    g("checkout", "-b", "pr")
    claude = (repo / "CLAUDE.md").read_text(encoding="utf-8").splitlines(True)
    claude[248] = "PR-EDIT claude\n"
    (repo / "CLAUDE.md").write_text("".join(claude), encoding="utf-8")
    trans = (repo / "translation.py").read_text(encoding="utf-8").splitlines(True)
    trans[335] = "PR-EDIT translation\n"
    (repo / "translation.py").write_text("".join(trans), encoding="utf-8")
    g("add", "CLAUDE.md", "translation.py")
    g("commit", "-m", "pr change")
    reviewed = g("rev-parse", "HEAD")
    if alter:
        claude = (repo / "CLAUDE.md").read_text(encoding="utf-8").splitlines(True)
        claude[248] = "PR-EDIT claude-2\n"
        (repo / "CLAUDE.md").write_text("".join(claude), encoding="utf-8")
        g("add", "CLAUDE.md")
        g("commit", "-m", "pr line changed")
    g("checkout", "main")
    claude_text = "".join(f"MAIN {i}\n" for i in range(9)) + (repo / "CLAUDE.md").read_text(encoding="utf-8")
    claude = claude_text.splitlines(True)
    claude[255] = "MAIN-CONTEXT was line 247\n"
    (repo / "CLAUDE.md").write_text("".join(claude), encoding="utf-8")
    trans_text = "".join(f"MAIN {i}\n" for i in range(3)) + (repo / "translation.py").read_text(encoding="utf-8")
    trans = trans_text.splitlines(True)
    trans[336] = "MAIN-CONTEXT translation\n"
    (repo / "translation.py").write_text("".join(trans), encoding="utf-8")
    g("add", "CLAUDE.md", "translation.py")
    g("commit", "-m", "main moves")
    g("checkout", "pr")
    g("merge", "--no-ff", "main", "-m", "merge main")
    return repo, reviewed, g("rev-parse", "HEAD")


def test_codex_review_carries_when_main_shifts_hunks_in_a_touched_file(tmp_path: Path) -> None:
    """#456: main moved @@ -246 to @@ -255 in CLAUDE.md and @@ -333 to @@ -336 in translation.py.

    The raw diffs differ (index hashes, hunk headers, context). The PR's added and removed lines
    do not, so the review carries. On the old line-ending-only normalizer this assertion fails.
    """
    repo, reviewed, head = _shifted_hunk_repo(tmp_path, alter=False)
    raw_reviewed = _raw_three_dot(repo, reviewed)
    raw_head = _raw_three_dot(repo, head)
    assert raw_reviewed != raw_head
    assert "@@ -246," in raw_reviewed and "@@ -255," not in raw_reviewed
    assert "@@ -255," in raw_head and "@@ -246," not in raw_head
    assert "@@ -333," in raw_reviewed and "@@ -336," not in raw_reviewed
    assert "@@ -336," in raw_head and "@@ -333," not in raw_head
    assert "MAIN-CONTEXT was line 247" in raw_head
    norm = gate._norm_diff(raw_reviewed)
    assert norm == gate._norm_diff(raw_head)
    assert "@@" not in norm and "\nindex " not in norm and "MAIN-CONTEXT" not in norm
    assert "+PR-EDIT claude\n" in norm and "+PR-EDIT translation\n" in norm
    carry = gate.git_carry_steps(repo, reviewed, head)
    assert carry is not None and carry[0] == carry[1][0][1]
    notes: list[str] = []
    assert _at(head, reviewed, carry, [_codex(sha=reviewed)], notes) == (True, ["all gates passed"])
    assert notes == [f"{gate.CARRY_NOTE_PREFIX}{reviewed}"]


def test_codex_review_does_not_carry_when_the_prs_own_lines_change(tmp_path: Path) -> None:
    """The same line-number shift as #456, plus a real change to the PR's added line. Carry fails."""
    repo, reviewed, head = _shifted_hunk_repo(tmp_path, alter=True)
    raw_reviewed = _raw_three_dot(repo, reviewed)
    raw_head = _raw_three_dot(repo, head)
    assert "@@ -255," in raw_head
    assert "+PR-EDIT claude\n" in raw_reviewed and "+PR-EDIT claude-2\n" in raw_head
    carry = gate.git_carry_steps(repo, reviewed, head)
    assert carry is None or any(diff != carry[0] for _, diff in carry[1])
    notes: list[str] = []
    ok, why = _at(head, reviewed, carry, [_codex(sha=reviewed)], notes)
    assert not ok and any("another commit" in w for w in why) and notes == []


def _auth_file(public: str, admin: str) -> str:
    return (
        "def public_page():\n"
        f"    require_auth = {public}\n"
        "    return\n"
        "\n"
        "def admin_page():\n"
        f"    require_auth = {admin}\n"
        "    return\n"
    )


def test_codex_review_does_not_carry_when_the_same_edit_moves_inside_the_file(tmp_path: Path) -> None:
    """Codex on #473: moving True -> False from public_page to admin_page is a new edit.

    The added and removed lines match, so a fingerprint that drops hunk headers would carry.
    The commit is not a merge of main, so the full diff has to match and carry refuses.
    """
    repo = _init_repo(tmp_path)
    (repo / "auth.py").write_text(_auth_file("True", "True"), encoding="utf-8")
    _git(repo, "add", "auth.py")
    _git(repo, "commit", "-m", "base")
    _git(repo, "checkout", "-b", "pr")
    (repo / "auth.py").write_text(_auth_file("False", "True"), encoding="utf-8")
    _git(repo, "add", "auth.py")
    _git(repo, "commit", "-m", "public off")
    reviewed = _git(repo, "rev-parse", "HEAD")
    (repo / "auth.py").write_text(_auth_file("True", "False"), encoding="utf-8")
    _git(repo, "add", "auth.py")
    _git(repo, "commit", "-m", "admin off")
    head = _git(repo, "rev-parse", "HEAD")
    raw_reviewed = _raw_three_dot(repo, reviewed)
    raw_head = _raw_three_dot(repo, head)
    assert gate._norm_diff(raw_reviewed) != gate._norm_diff(raw_head)
    assert "public_page" in raw_reviewed and "admin_page" in raw_head
    assert gate.git_carry_steps(repo, reviewed, head) is None
    notes: list[str] = []
    ok, why = _at(head, reviewed, None, [_codex(sha=reviewed)], notes)
    assert not ok and any("another commit" in w for w in why) and notes == []


def test_a_merge_of_main_carries_when_another_file_repeats_the_same_lines(tmp_path: Path) -> None:
    """Codex on #473: main may change another file with the same text, including a blank line.

    The pull request's three-dot diff does not change. The retouch check has to keep the file
    with the line, or this clean merge is refused.
    """
    repo = _init_repo(tmp_path)
    (repo / "a.py").write_text("flag = True\n", encoding="utf-8")
    (repo / "b.py").write_text("flag = True\n", encoding="utf-8")
    (repo / "pad.py").write_text("keep\n", encoding="utf-8")
    (repo / "notes.txt").write_text("keep\n", encoding="utf-8")
    _git(repo, "add", "a.py", "b.py", "pad.py", "notes.txt")
    _git(repo, "commit", "-m", "base")
    _git(repo, "checkout", "-b", "pr")
    (repo / "a.py").write_text("flag = False\n", encoding="utf-8")
    (repo / "pad.py").write_text("keep\n\n", encoding="utf-8")
    _git(repo, "add", "a.py", "pad.py")
    _git(repo, "commit", "-m", "pr change")
    reviewed = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "main")
    (repo / "b.py").write_text("flag = False\n", encoding="utf-8")
    (repo / "notes.txt").write_text("keep\n\n", encoding="utf-8")
    _git(repo, "add", "b.py", "notes.txt")
    _git(repo, "commit", "-m", "main moves")
    _git(repo, "checkout", "pr")
    _git(repo, "merge", "--no-ff", "main", "-m", "merge main")
    head = _git(repo, "rev-parse", "HEAD")
    assert _raw_three_dot(repo, reviewed) == _raw_three_dot(repo, head)
    carry = gate.git_carry_steps(repo, reviewed, head)
    assert carry is not None and carry[0] == carry[1][0][1]
    notes: list[str] = []
    assert _at(head, reviewed, carry, [_codex(sha=reviewed)], notes) == (True, ["all gates passed"])


def test_a_quoted_path_retouch_does_not_carry() -> None:
    """Codex on #473: git quotes café.py as ``caf\\303\\251.py``. The retouch check must decode that path.

    The three-dot diffs match, and the merge patch names the real file. Before decoding, the
    quoted header is dropped and the old review carries over the changed code.
    """
    reviewed, head = "b" * 40, "c" * 40
    quoted = (
        'diff --git "a/caf\\303\\251.py" "b/caf\\303\\251.py"\n'
        "index 1111111..2222222 100644\n"
        '--- "a/caf\\303\\251.py"\n'
        '+++ "b/caf\\303\\251.py"\n'
        "@@ -1,5 +1,5 @@\n"
        " def public():\n"
        "-    flag = True\n"
        "+    flag = False\n"
    )

    def fetch_json(endpoint: str) -> dict[str, Any] | None:
        if endpoint.endswith(f"/commits/{head}"):
            return {
                "sha": head,
                "parents": [{"sha": reviewed}, {"sha": "e" * 40}],
                "files": [{
                    "filename": "café.py",
                    "status": "modified",
                    "patch": "@@ -1,5 +1,5 @@\n def admin():\n-    flag = True\n+    flag = False\n",
                }],
            }
        if endpoint.endswith("...main"):
            return {"status": "ahead"}
        if "/compare/main..." in endpoint:
            return {"files": [{"filename": "café.py"}]}
        return None

    def fetch_text(endpoint: str, accept: str) -> str | None:
        assert accept == "application/vnd.github.diff"
        return quoted

    assert gate._hunk_changes(quoted) == {("café.py", "-    flag = True"), ("café.py", "+    flag = False")}
    assert gate.api_carry_steps("o/r", reviewed, head, fetch_json=fetch_json, fetch_text=fetch_text) is None


def test_a_merge_that_moves_the_edit_under_another_function_does_not_carry(tmp_path: Path) -> None:
    """Codex on #473: main swaps two identical functions and the resolution leaves False on the first body.

    The added and removed lines are still True to False. The line above the edit changes from
    public_page to admin_page, so the old review must not carry.
    """
    repo = _init_repo(tmp_path)
    original = (
        "def public_page():\n"
        "    require_auth = True\n"
        "    return\n"
        "\n"
        "def admin_page():\n"
        "    require_auth = True\n"
        "    return\n"
    )
    (repo / "auth.py").write_text(original, encoding="utf-8")
    _git(repo, "add", "auth.py")
    _git(repo, "commit", "-m", "base")
    _git(repo, "checkout", "-b", "pr")
    (repo / "auth.py").write_text(
        original.replace("def public_page():\n    require_auth = True\n", "def public_page():\n    require_auth = False\n", 1),
        encoding="utf-8",
    )
    _git(repo, "add", "auth.py")
    _git(repo, "commit", "-m", "public off")
    reviewed = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "main")
    (repo / "auth.py").write_text(
        "def admin_page():\n"
        "    require_auth = True\n"
        "    return\n"
        "\n"
        "def public_page():\n"
        "    require_auth = True\n"
        "    return\n",
        encoding="utf-8",
    )
    _git(repo, "add", "auth.py")
    _git(repo, "commit", "-m", "swap")
    _git(repo, "checkout", "pr")
    merge = subprocess.run(["git", "-C", str(repo), "merge", "--no-ff", "main", "-m", "merge main"], check=False)
    assert merge.returncode != 0
    (repo / "auth.py").write_text(
        "def admin_page():\n"
        "    require_auth = False\n"
        "    return\n"
        "\n"
        "def public_page():\n"
        "    require_auth = True\n"
        "    return\n",
        encoding="utf-8",
    )
    _git(repo, "add", "auth.py")
    _git(repo, "commit", "--no-edit")
    head = _git(repo, "rev-parse", "HEAD")
    raw_reviewed = _raw_three_dot(repo, reviewed)
    raw_head = _raw_three_dot(repo, head)
    assert "def public_page():" in raw_reviewed and "def admin_page():" in raw_head
    assert "-    require_auth = True\n+    require_auth = False\n" in raw_reviewed
    assert "-    require_auth = True\n+    require_auth = False\n" in raw_head
    carry = gate.git_carry_steps(repo, reviewed, head)
    notes: list[str] = []
    ok, why = _at(head, reviewed, carry, [_codex(sha=reviewed)], notes)
    assert not ok and any("another commit" in w for w in why) and notes == []
    reviewed_sha, head_sha = "b" * 40, "c" * 40

    def fetch_json(endpoint: str) -> dict[str, Any] | None:
        if endpoint.endswith(f"/commits/{head_sha}"):
            return {"sha": head_sha, "parents": [{"sha": reviewed_sha}, {"sha": "e" * 40}], "files": []}
        if endpoint.endswith("...main"):
            return {"status": "ahead"}
        if "/compare/main..." in endpoint:
            return {"files": [{"filename": "auth.py"}]}
        return None

    def fetch_text(endpoint: str, accept: str) -> str | None:
        assert accept == "application/vnd.github.diff"
        if endpoint.endswith(reviewed_sha):
            return raw_reviewed
        return raw_head

    api = gate.api_carry_steps("o/r", reviewed_sha, head_sha, fetch_json=fetch_json, fetch_text=fetch_text)
    api_notes: list[str] = []
    api_ok, api_why = _at(head_sha, reviewed_sha, api, [_codex(sha=reviewed_sha)], api_notes)
    assert not api_ok and any("another commit" in w for w in api_why) and api_notes == []


def test_a_merge_that_splits_one_hunk_still_carries(tmp_path: Path) -> None:
    """Codex on #473: main inserts lines between two edits and Git splits their one hunk into two.

    Both hunks name ``def page():`` and the line above each edit is unchanged. Counting the
    function name once per hunk makes the merged fingerprint longer, so the old review is dropped.
    """
    repo = _init_repo(tmp_path)
    original = (
        "# banner\n"
        "def page():\n"
        "    keep1 = 1\n"
        "    keep2 = 2\n"
        "    keep3 = 3\n"
        "    keep4 = 4\n"
        "    first = True\n"
        "    mid1 = 1\n"
        "    mid2 = 2\n"
        "    mid3 = 3\n"
        "    second = True\n"
        "    tail = 1\n"
    )
    (repo / "page.py").write_text(original, encoding="utf-8")
    _git(repo, "add", "page.py")
    _git(repo, "commit", "-m", "base")
    _git(repo, "checkout", "-b", "pr")
    (repo / "page.py").write_text(
        original.replace("    first = True\n", "    first = False\n").replace("    second = True\n", "    second = False\n"),
        encoding="utf-8",
    )
    _git(repo, "add", "page.py")
    _git(repo, "commit", "-m", "both off")
    reviewed = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "main")
    inserted = original.replace(
        "    mid1 = 1\n    mid2 = 2\n",
        "    mid1 = 1\n" + "".join(f"    extra_{i} = 0\n" for i in range(8)) + "    mid2 = 2\n",
    )
    (repo / "page.py").write_text(inserted, encoding="utf-8")
    _git(repo, "add", "page.py")
    _git(repo, "commit", "-m", "main inserts")
    _git(repo, "checkout", "pr")
    _git(repo, "merge", "--no-ff", "main", "-m", "merge main")
    head = _git(repo, "rev-parse", "HEAD")
    raw_reviewed = _raw_three_dot(repo, reviewed)
    raw_head = _raw_three_dot(repo, head)
    reviewed_hunks = [line for line in raw_reviewed.splitlines() if line.startswith("@@")]
    head_hunks = [line for line in raw_head.splitlines() if line.startswith("@@")]
    assert len(reviewed_hunks) == 1 and len(head_hunks) == 2
    assert all("def page():" in line for line in reviewed_hunks + head_hunks)
    assert "-    first = True\n+    first = False\n" in raw_reviewed
    assert "-    second = True\n+    second = False\n" in raw_reviewed
    assert "-    first = True\n+    first = False\n" in raw_head
    assert "-    second = True\n+    second = False\n" in raw_head
    parent = _git(repo, "diff", "--no-color", "--no-ext-diff", "HEAD^1", "HEAD", "--", "page.py")
    assert "+    extra_0 = 0\n" in parent
    assert gate._retouches(raw_reviewed, parent) is False
    assert gate._norm_diff(raw_reviewed) == gate._norm_diff(raw_head)
    carry = gate.git_carry_steps(repo, reviewed, head)
    assert carry is not None and carry[0] == carry[1][-1][1]
    notes: list[str] = []
    assert _at(head, reviewed, carry, [_codex(sha=reviewed)], notes) == (True, ["all gates passed"])
    reviewed_sha, head_sha = "b" * 40, "c" * 40
    patch = "@@" + parent.split("@@", 1)[1]

    def fetch_json(endpoint: str) -> dict[str, Any] | None:
        if endpoint.endswith(f"/commits/{head_sha}"):
            return {
                "sha": head_sha,
                "parents": [{"sha": reviewed_sha}, {"sha": "e" * 40}],
                "files": [{"filename": "page.py", "status": "modified", "patch": patch}],
            }
        if endpoint.endswith("...main"):
            return {"status": "ahead"}
        if "/compare/main..." in endpoint:
            return {"files": [{"filename": "page.py"}]}
        return None

    def fetch_text(endpoint: str, accept: str) -> str | None:
        assert accept == "application/vnd.github.diff"
        if endpoint.endswith(reviewed_sha):
            return raw_reviewed
        return raw_head

    api = gate.api_carry_steps("o/r", reviewed_sha, head_sha, fetch_json=fetch_json, fetch_text=fetch_text)
    api_notes: list[str] = []
    assert _at(head_sha, reviewed_sha, api, [_codex(sha=reviewed_sha)], api_notes) == (True, ["all gates passed"])


def test_an_empty_commit_after_a_shifted_hunk_still_carries(tmp_path: Path) -> None:
    """Codex on #473: an empty commit after a merge of main changes no file, so the carry holds."""
    repo, reviewed, head = _shifted_hunk_repo(tmp_path, alter=False)
    assert gate.git_carry_steps(repo, reviewed, head) is not None
    _git(repo, "commit", "--allow-empty", "-m", "empty")
    empty = _git(repo, "rev-parse", "HEAD")
    assert _raw_three_dot(repo, head) == _raw_three_dot(repo, empty)
    carry = gate.git_carry_steps(repo, reviewed, empty)
    assert carry is not None and carry[0] == carry[1][-1][1]
    notes: list[str] = []
    assert _at(empty, reviewed, carry, [_codex(sha=reviewed)], notes) == (True, ["all gates passed"])


def test_a_spaced_path_retouch_does_not_carry(tmp_path: Path) -> None:
    """Codex on #473: ``diff --git a/auth check.py b/auth check.py`` is unquoted. The path must be kept.

    A merge that moves the reviewed replacement inside that file must not carry. A header whose
    path cannot be read must refuse the carry instead of ignoring the file.
    """
    repo = _init_repo(tmp_path)
    name = "auth check.py"
    body = "def public():\n    flag = True\n\ndef admin():\n    flag = True\n"
    (repo / name).write_text(body, encoding="utf-8")
    _git(repo, "add", "--", name)
    _git(repo, "commit", "-m", "base")
    _git(repo, "checkout", "-b", "pr")
    (repo / name).write_text(body.replace("def public():\n    flag = True\n", "def public():\n    flag = False\n", 1), encoding="utf-8")
    _git(repo, "add", "--", name)
    _git(repo, "commit", "-m", "public off")
    reviewed = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "main")
    (repo / "notes.txt").write_text("main\n", encoding="utf-8")
    _git(repo, "add", "notes.txt")
    _git(repo, "commit", "-m", "main note")
    _git(repo, "checkout", "pr")
    _git(repo, "merge", "--no-ff", "main", "-m", "merge main")
    (repo / name).write_text(body.replace("def admin():\n    flag = True\n", "def admin():\n    flag = False\n", 1), encoding="utf-8")
    _git(repo, "add", "--", name)
    _git(repo, "commit", "--amend", "--no-edit")
    head = _git(repo, "rev-parse", "HEAD")
    raw = _raw_three_dot(repo, reviewed)
    assert "a/auth check.py b/auth check.py" in raw.splitlines()[0]
    assert gate.git_carry_steps(repo, reviewed, head) is None
    broken = "diff --git a/not a path\n@@ -1 +1 @@\n-old\n+new\n"
    assert gate._hunk_changes(broken) is None


def test_an_unchanged_topic_merge_carries_on_the_api_path() -> None:
    """Codex on #473: a merge that is not main, with the same full diff, must carry on the API path too."""
    reviewed, head = "b" * 40, "c" * 40
    diff = "diff --git a/f.py b/f.py\n@@ -1 +1 @@\n-old\n+new\n"

    def fetch_json(endpoint: str) -> dict[str, Any] | None:
        if endpoint.endswith(f"/commits/{head}"):
            return {"sha": head, "parents": [{"sha": reviewed}, {"sha": "d" * 40}], "files": []}
        if endpoint.endswith("...main"):
            return {"status": "diverged", "files": []}
        if "/compare/main..." in endpoint:
            return {"files": [{"filename": "f.py"}]}
        return None

    def fetch_text(endpoint: str, accept: str) -> str | None:
        assert accept == "application/vnd.github.diff"
        return diff

    got = gate.api_carry_steps("o/r", reviewed, head, fetch_json=fetch_json, fetch_text=fetch_text)
    assert got is not None and got[0] == got[1][0][1]


def test_a_hunk_line_that_looks_like_a_file_header_stays_a_change() -> None:
    """Codex on #473: an added line ``++ b/other`` is ``+++ b/other`` inside a hunk, not a new file."""
    reviewed, head = "b" * 40, "c" * 40
    same = (
        "diff --git a/f.py b/f.py\n"
        "@@ -1,5 +1,5 @@\n"
        " def public():\n"
        "-    flag = True\n"
        "+    flag = False\n"
        " def admin():\n"
        "     flag = True\n"
    )
    moved = (
        "diff --git a/f.py b/f.py\n"
        "@@ -1,5 +1,5 @@\n"
        " def public():\n"
        "     flag = True\n"
        " def admin():\n"
        "-    flag = True\n"
        "+    flag = False\n"
    )

    def fetch_json(endpoint: str) -> dict[str, Any] | None:
        if endpoint.endswith(f"/commits/{head}"):
            return {
                "sha": head,
                "parents": [{"sha": reviewed}, {"sha": "e" * 40}],
                "files": [{
                    "filename": "f.py",
                    "status": "modified",
                    "patch": (
                        "@@ -1,5 +1,6 @@\n"
                        " def public():\n"
                        "-    flag = False\n"
                        "+    flag = True\n"
                        "+++ b/other\n"
                        " def admin():\n"
                        "-    flag = True\n"
                        "+    flag = False\n"
                    ),
                }],
            }
        if endpoint.endswith("...main"):
            return {"status": "ahead"}
        if "/compare/main..." in endpoint:
            return {"files": [{"filename": "f.py"}]}
        return None

    def fetch_text(endpoint: str, accept: str) -> str | None:
        assert accept == "application/vnd.github.diff"
        if endpoint.endswith(reviewed):
            return same
        return moved

    assert gate.api_carry_steps("o/r", reviewed, head, fetch_json=fetch_json, fetch_text=fetch_text) is None


def test_a_filename_with_a_newline_cannot_inject_another_path() -> None:
    """Codex on #473: an API filename ``auth\\n+++ b/other.py`` must not retarget the patch."""
    reviewed, head = "b" * 40, "c" * 40
    name = "auth\n+++ b/other.py"
    quoted = (
        'diff --git "a/auth\\n+++ b/other.py" "b/auth\\n+++ b/other.py"\n'
        "@@ -1,5 +1,5 @@\n"
        " def public():\n"
        "-    flag = True\n"
        "+    flag = False\n"
        " def admin():\n"
        "     flag = True\n"
    )
    moved = (
        'diff --git "a/auth\\n+++ b/other.py" "b/auth\\n+++ b/other.py"\n'
        "@@ -1,5 +1,5 @@\n"
        " def public():\n"
        "     flag = True\n"
        " def admin():\n"
        "-    flag = True\n"
        "+    flag = False\n"
    )

    def fetch_json(endpoint: str) -> dict[str, Any] | None:
        if endpoint.endswith(f"/commits/{head}"):
            return {
                "sha": head,
                "parents": [{"sha": reviewed}, {"sha": "e" * 40}],
                "files": [{
                    "filename": name,
                    "status": "modified",
                    "patch": (
                        "@@ -1,5 +1,6 @@\n"
                        " def public():\n"
                        "-    flag = False\n"
                        "+    flag = True\n"
                        "+++ b/other.py\n"
                        " def admin():\n"
                        "-    flag = True\n"
                        "+    flag = False\n"
                    ),
                }],
            }
        if endpoint.endswith("...main"):
            return {"status": "ahead"}
        if "/compare/main..." in endpoint:
            return {"files": [{"filename": name}]}
        return None

    def fetch_text(endpoint: str, accept: str) -> str | None:
        assert accept == "application/vnd.github.diff"
        if endpoint.endswith(reviewed):
            return quoted
        return moved

    assert gate.api_carry_steps("o/r", reviewed, head, fetch_json=fetch_json, fetch_text=fetch_text) is None


def _uni(path: str, hunk: str, *, index: str = "1111111..2222222", header: str = "") -> str:
    meta = header or f"index {index} 100644\n"
    return f"diff --git a/{path} b/{path}\n{meta}--- a/{path}\n+++ b/{path}\n{hunk}"


def _carry_decision(reviewed_diff: str, head_diff: str, *, merge: bool = False) -> tuple[bool, list[str], list[str]]:
    reviewed, head = "b" * 40, "c" * 40
    parents = [{"sha": reviewed}, {"sha": "e" * 40}] if merge else [{"sha": reviewed}]

    def fetch_json(endpoint: str) -> dict[str, Any] | None:
        if endpoint.endswith(f"/commits/{head}"):
            return {"sha": head, "parents": parents, "files": []}
        if endpoint.endswith("...main"):
            return {"status": "ahead", "files": []}
        if "/compare/main..." in endpoint:
            return {"files": [{"filename": "f"}]}
        return None

    def fetch_text(endpoint: str, accept: str) -> str | None:
        assert accept == gate._DIFF_ACCEPT
        if endpoint.endswith(reviewed):
            return reviewed_diff
        if endpoint.endswith(head):
            return head_diff
        return None

    carry = gate.api_carry_steps("o/r", reviewed, head, fetch_json=fetch_json, fetch_text=fetch_text)
    notes: list[str] = []
    ok, why = _at(head, reviewed, carry, [_codex(sha=reviewed)], notes)
    return ok, why, notes


def _rename(target: str, similarity: str, index: str, hunk: str) -> str:
    return (
        f"diff --git a/old.py b/{target}\n"
        f"similarity index {similarity}\n"
        f"rename from old.py\n"
        f"rename to {target}\n"
        f"index {index}\n"
        f"--- a/old.py\n"
        f"+++ b/{target}\n"
        f"{hunk}"
    )


@pytest.mark.parametrize(
    ("reviewed", "head"),
    [
        pytest.param(
            _uni("f", "@@ -10,6 +10,6 @@\n far\n ctx\n-old\n+new\n ctx\n"),
            _uni("f", "@@ -40,6 +48,6 @@\n other\n ctx\n-old\n+new\n ctx\n", index="aaaaaaa..bbbbbbb"),
            id="index-hunk-and-context",
        ),
        pytest.param(
            _uni("f", "@@ -10,8 +10,8 @@\n ctx\n-old1\n+new1\n ctx\n ctx\n-old2\n+new2\n ctx\n"),
            _uni("f", "@@ -10,4 +10,4 @@\n ctx\n-old1\n+new1\n ctx\n@@ -40,4 +50,4 @@\n ctx\n-old2\n+new2\n ctx\n", index="ccc..ddd"),
            id="one-hunk-split-into-two",
        ),
        pytest.param(
            _uni("f", "@@ -1 +1 @@\n-old\n+new\n"),
            _uni("f", "@@ -1 +1 @@\n-old\n+new\n").replace("\n", "\r\n"),
            id="crlf-diff-encoding",
        ),
        pytest.param(
            _rename("new.py", "90%", "111..222", "@@ -1,4 +1,4 @@\n far\n ctx\n-old\n+new\n ctx\n"),
            _rename("new.py", "70%", "333..444", "@@ -20,4 +30,4 @@\n other\n ctx\n-old\n+new\n ctx\n"),
            id="rename-similarity-and-context",
        ),
        pytest.param(
            (
                "diff --git a/a.txt b/b.txt\n"
                "similarity index 100%\n"
                "copy from a.txt\n"
                "copy to b.txt\n"
            ),
            (
                "diff --git a/a.txt b/b.txt\n"
                "similarity index 80%\n"
                "copy from a.txt\n"
                "copy to b.txt\n"
            ),
            id="copy-similarity",
        ),
        pytest.param(
            "diff --git a/bin.dat b/bin.dat\nindex 1111111..2222222 100644\nBinary files a/bin.dat and b/bin.dat differ\n"
            + _uni("f", "@@ -1,4 +1,4 @@\n far\n ctx\n-old\n+new\n ctx\n"),
            "diff --git a/bin.dat b/bin.dat\nindex 1111111..2222222 100644\nBinary files a/bin.dat and b/bin.dat differ\n"
            + _uni("f", "@@ -9,4 +12,4 @@\n other\n ctx\n-old\n+new\n ctx\n", index="999..888"),
            id="unchanged-binary-beside-a-shifted-hunk",
        ),
    ],
)
def test_carry_holds_for_the_same_added_and_removed_lines(reviewed: str, head: str) -> None:
    ok, why, notes = _carry_decision(reviewed, head, merge=True)
    assert ok and why == ["all gates passed"] and len(notes) == 1, (why, notes)


@pytest.mark.parametrize(
    ("reviewed", "head"),
    [
        pytest.param(
            _uni("f", "@@ -1 +1,2 @@\n+alpha\n+beta\n"),
            _uni("f", "@@ -1 +1,2 @@\n+beta\n+alpha\n"),
            id="reordered-added-lines",
        ),
        pytest.param(
            _uni("a.txt", "@@ -1 +1,2 @@\n line\n+unique\n"),
            _uni("b.txt", "@@ -1 +1,2 @@\n line\n+unique\n"),
            id="same-line-moved-to-another-file",
        ),
        pytest.param(
            _uni("f", "@@ -1 +1 @@\n-old\n+new\n"),
            _uni("f", "@@ -1 +1 @@\n-old\n+new \n"),
            id="trailing-space-on-an-added-line",
        ),
        pytest.param(
            _uni(
                "mode.txt",
                "@@ -1 +1 @@\n-hello\n+hello2\n",
                header="old mode 100644\nnew mode 100755\nindex aaa..bbb\n",
            ),
            _uni("mode.txt", "@@ -8 +8 @@\n-hello\n+hello2\n", index="ccc..ddd"),
            id="mode-change-beside-the-same-lines",
        ),
        pytest.param(
            "diff --git a/empty b/empty\nnew file mode 100644\nindex 0000000..e69de29\n",
            "diff --git a/empty b/empty\nnew file mode 100755\nindex 0000000..e69de29\n",
            id="empty-file-mode",
        ),
        pytest.param(
            _rename("new.py", "100%", "111..222", ""),
            _rename("other.py", "100%", "111..222", ""),
            id="rename-target",
        ),
        pytest.param(
            "diff --git a/a.txt b/b.txt\nsimilarity index 100%\ncopy from a.txt\ncopy to b.txt\n",
            "diff --git a/a.txt b/c.txt\nsimilarity index 100%\ncopy from a.txt\ncopy to c.txt\n",
            id="copy-destination",
        ),
        pytest.param(
            "diff --git a/bin.dat b/bin.dat\nindex 1111111..2222222 100644\nBinary files a/bin.dat and b/bin.dat differ\n",
            "diff --git a/bin.dat b/bin.dat\nindex 1111111..3333333 100644\nBinary files a/bin.dat and b/bin.dat differ\n",
            id="binary-blob",
        ),
        pytest.param(
            "diff --git a/bin.dat b/bin.dat\nindex aaa..bbb 100644\nGIT binary patch\nliteral 4\nabcd\n",
            "diff --git a/bin.dat b/bin.dat\nindex aaa..ccc 100644\nGIT binary patch\nliteral 4\nwxyz\n",
            id="binary-patch-body",
        ),
        pytest.param(
            (
                "diff --git a/f b/f\nnew file mode 100644\nindex 0000000..abc1234\n"
                "--- /dev/null\n+++ b/f\n@@ -0,0 +1 @@\n+hello\n"
            ),
            (
                "diff --git a/f b/f\ndeleted file mode 100644\nindex abc1234..0000000\n"
                "--- a/f\n+++ /dev/null\n@@ -1 +0,0 @@\n-hello\n"
            ),
            id="added-file-versus-deleted-file",
        ),
        pytest.param(
            _uni("f", "@@ -0,0 +1 @@\n+nonew\n\\ No newline at end of file\n"),
            _uni("f", "@@ -0,0 +1 @@\n+nonew\n"),
            id="missing-newline-marker",
        ),
        pytest.param(
            _uni("tricky.txt", "@@ -1,3 +1,2 @@\n keep\n--- a/file\n end\n"),
            _uni("tricky.txt", "@@ -1,2 +1,2 @@\n keep\n end\n", index="3333333..4444444"),
            id="removed-line-that-looks-like-a-header",
        ),
        pytest.param(
            _uni("tricky.txt", "@@ -1 +1,2 @@\n keep\n+++ b/file\n"),
            _uni("tricky.txt", "@@ -1 +1 @@\n keep\n", index="3333333..4444444"),
            id="added-line-that-looks-like-a-header",
        ),
        pytest.param(
            _uni("f", "@@ -1 +1 @@\n-old\n+new\n"),
            _uni("f", "@@ -1 +1 @@\n-old\n+new\r\n"),
            id="carriage-return-on-an-added-line",
        ),
    ],
)
def test_carry_fails_when_the_prs_own_change_is_different(reviewed: str, head: str) -> None:
    ok, why, notes = _carry_decision(reviewed, head)
    assert not ok and any("another commit" in w for w in why) and notes == [], (why, notes)


def test_id_str_takes_only_a_positive_int() -> None:
    """KAN-345: a digit string, 0, a negative and a bool are not ids (ids parsed from a URL stay strings)."""
    gate = load_script("pr_gate")
    assert gate._id_str(12) == "12"
    for bad in ("12", "", 0, -3, True, None, 1.0):
        assert gate._id_str(bad) == "", bad


@pytest.mark.parametrize("path", [".github/CODEOWNERS", "CODEOWNERS", "docs/CODEOWNERS", ".github/codeowners"])
def test_kan_343_the_code_owners_file_waits_for_vickey(path: str) -> None:
    """The file that names who must approve a needs-vickey PR is itself a merge input (KAN-343)."""
    assert gate.is_paid_run_path(path), path
    for status in ("modified", "added", "removed"):
        assert gate.classify([CF(path, status)], is_fork=False)[0] == "needs-vickey", (path, status)
    assert gate.paid_category(path) == "merge check"  # NEEDS_VICKEY_SUMMARY names it, pr-gate.yml stays as is


def _tests_files_paid_entry_points_import() -> set[str]:
    """The files under tests/ that the eval modules a paid run reaches import, lazy imports and package files too."""
    mods = _evals_modules()
    todo = [(mods[name].relative_to(ROOT).as_posix()) for name in _paid_eval_closure()]
    found: set[str] = set()
    seen: set[str] = set()
    while todo:
        rel = todo.pop()
        if rel in seen:
            continue
        seen.add(rel)
        package = rel.split("/")[:-1]
        for node in ast.walk(ast.parse((ROOT / rel).read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = package[: len(package) - node.level + 1] if node.level else []
                module = ".".join([*base, *([node.module] if node.module else [])])
                names = [module, *(f"{module}.{alias.name}" for alias in node.names)]
            else:
                continue
            for name in names:
                parts = name.split(".")
                if parts[0] != "tests":
                    continue
                for end in range(1, len(parts) + 1):  # each package on the way runs its __init__.py
                    path = "/".join(parts[:end])
                    for hit in (f"{path}.py", f"{path}/__init__.py"):
                        if (ROOT / hit).is_file():
                            found.add(hit)
                            todo.append(hit)
    return found


def test_a_tests_file_that_a_paid_run_imports_waits_for_vickey() -> None:
    found = _tests_files_paid_entry_points_import()
    assert {"tests/__init__.py", "tests/browser_e2e/__init__.py", "tests/browser_e2e/site.py",
            "tests/browser_e2e/task_pages.py", "tests/run_room_report.py"} <= found
    for path in sorted(found):
        assert gate.classify([gate.ChangedFile(path, "modified")], False)[0] == "needs-vickey", path
        assert _is_owned(path), path


# KAN-343: a small CODEOWNERS reader that follows GitHub's documented gitignore-style rules, so the file can be checked
# against the gate. Only the syntax the file is allowed to use is supported: anchored "/", "**", "*", "?", trailing "/".
CODEOWNERS_FILE = ROOT / ".github" / "CODEOWNERS"
CODEOWNER = "@vickey-kapoor"


def _codeowners_regex(pattern: str, reference: bool = False) -> re.Pattern[str]:
    anchored = pattern.startswith("/")
    dir_only = pattern.endswith("/")
    segments = pattern.strip("/").split("/")
    # GitHub: "docs/*" matches docs/getting-started.md but not docs/build-app/troubleshooting.md, so only a literal last
    # name also covers what is under a directory of that name.
    # reference=True is the other reading, the hmarr/codeowners matcher: any last name except a bare "*" also matches
    # what is under a directory of that name. The file has to be safe under both readings.
    literal_last = not set(segments[-1]) & set("*?") or (reference and segments[-1] not in ("*", "**"))
    out = ""
    for i, seg in enumerate(segments):
        last = i == len(segments) - 1
        if seg == "**":
            out += ".*" if last else "(?:[^/]+/)*"  # zero or more whole segments
            continue
        out += "".join("[^/]*" if c == "*" else "[^/]" if c == "?" else re.escape(c) for c in seg)
        out += "" if last else "/"
    head = "^" if anchored else "^(?:.*/)?"
    tail = "/.*$" if dir_only else "(?:/.*)?$" if literal_last else "$"
    return re.compile(head + out + tail)


def _codeowners_rules(
    text: str | None = None, reference: bool = False
) -> list[tuple[str, list[str], re.Pattern[str]]]:
    if text is None:
        text = CODEOWNERS_FILE.read_text(encoding="utf-8")
    rules = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        pattern, *owners = line.split()
        rules.append((pattern, owners, _codeowners_regex(pattern, reference)))
    return rules


def _is_owned(path: str, rules: list[tuple[str, list[str], re.Pattern[str]]] | None = None) -> bool:
    """The last matching line wins; a line with no owner makes the file ownerless."""
    owned = False
    for _pattern, owners, regex in rules if rules is not None else _codeowners_rules():
        if regex.match(path):
            owned = bool(owners)
    return owned


def test_the_codeowners_matcher_follows_githubs_rules() -> None:
    rules = _codeowners_rules(
        "/a/ @o\n/b/**/c.md @o\n/d/*.json @o\n/e/? @o\nf.txt @o\ng/ @o\n/h/**/.* @o\n/h/**/.*/ @o\n/a/x.py\n/docs/* @o\n.c @o\n"
    )
    owned = {
        "a/y.py": True,  # under an anchored directory
        "a/x.py": False,  # the last line, with no owner, wins
        "q/a/y.py": False,  # anchored: not at another depth
        "b/c.md": True,  # /**/ may be zero segments
        "b/m/n/c.md": True,
        "b/c.txt": False,
        "d/x.json": True,
        "d/m/x.json": False,  # * stays inside one segment
        "d/.json": True,  # * matches a leading dot
        "e/z": True,
        "e/zz": False,
        "f.txt": True,  # unanchored: any depth
        "m/n/f.txt": True,
        "f.txt/x": True,  # a file name also matches a directory of that name
        "g/x": True,
        "m/g/x": True,
        "g": False,  # trailing slash: directory only
        "h/.hidden/notes.md": True,  # via the dot-folder line: a globbed last name does not cover what is under it
        "h/m/.x": True,
        "h/notes.md": False,
        "docs/getting-started.md": True,  # GitHub's own example for docs/*
        "docs/build-app/troubleshooting.md": False,
        ".c": True,  # a literal name covers a file ...
        "m/.c/x": True,  # ... and the contents of a directory of that name
    }
    for path, expected in owned.items():
        assert _is_owned(path, rules) is expected, path


def test_the_codeowners_matcher_has_a_directory_only_starred_line_and_a_reference_reading() -> None:
    text = "/a/ @o\n/a/**/*.md\n/a/**/*.md/ @o\n"
    for reference in (False, True):
        rules = _codeowners_rules(text, reference)
        assert not _is_owned("a/notes.md", rules), reference  # the free file
        assert _is_owned("a/x/notes.md/run.py", rules), reference  # a folder named like it is owned again
        assert not _is_owned("a/x/notes.md", rules), reference  # the trailing slash is directory only
    only_ownerless = "/a/ @o\n/a/**/*.md\n"
    assert _is_owned("a/notes.md/run.py", _codeowners_rules(only_ownerless))  # GitHub's reading: not covered
    assert not _is_owned("a/notes.md/run.py", _codeowners_rules(only_ownerless, True))  # the reference reading covers it


def test_the_codeowners_file_uses_only_the_syntax_the_matcher_reads() -> None:
    rules = _codeowners_rules()
    assert rules
    for pattern, owners, _regex in rules:
        assert not set(pattern) & set("![]\\"), pattern
        assert pattern.startswith("/") or "/" not in pattern.rstrip("/"), pattern  # anchored, or any depth
        assert all(owner == CODEOWNER for owner in owners), (pattern, owners)


def test_codeowners_gives_the_gates_answer_for_the_edge_paths() -> None:
    rules = _codeowners_rules()
    assert _is_owned("scripts/.hidden/notes.md", rules)
    assert not _is_owned("scripts/notes.md", rules)
    assert not _is_owned("evals/recordings/osw_x.json", rules)
    assert _is_owned("evals/.hidden/notes.md", rules)
    assert _is_owned("infra/a/.hidden/notes.md", rules)
    assert _is_owned("scripts/.hidden.md", rules)
    assert _is_owned("src/.claude/settings.json", rules)
    assert _is_owned("src/.claude", rules)  # a file named .claude is held by the gate too
    assert not _is_owned("src/operon/agent/loop.py", rules)


def _gate_holds(path: str, status: str = "modified") -> bool:
    return gate.classify([CF(path, status)], is_fork=False)[0] == "needs-vickey"


@pytest.mark.parametrize("reference", [False, True], ids=["githubs-reading", "reference-reading"])
def test_codeowners_owns_exactly_the_tracked_files_the_gate_holds_for_vickey(reference: bool) -> None:
    """KAN-343: every .claude file is held by the gate, and the owners file owns the whole folder."""
    rules = _codeowners_rules(reference=reference)
    not_owned = []
    owned_but_free = []
    for path in sorted(_tracked_paths()):
        owned, held = _is_owned(path, rules), _gate_holds(path)
        if held and not owned:
            not_owned.append(path)
        if owned and not held:
            owned_but_free.append(path)
    print("needs-vickey in the gate but not owned:", not_owned)
    print("owned but not needs-vickey in the gate:", owned_but_free)
    assert not not_owned
    assert not owned_but_free


def _sample_new_paths() -> list[str]:
    samples = []
    for rule in gate.CLASS_RULES:
        if rule.kind != "paid":
            continue
        sample = rule.pattern.replace("**", "new_dir/new_file.py").replace("*", "new")
        samples.append(sample)
        if rule.pattern.endswith(".py") and "*" not in rule.pattern:
            samples.append(rule.pattern[:-3] + "/__init__.py")  # a package that shadows the module (KAN-230)
    return samples


CODEOWNERS_EXTRA_SAMPLES: tuple[str, ...] = (
    ".github/actions/a/action.yml",
    ".mcp.json",
    "sub/.mcp.json",
    ".claude/settings.json",
    "src/.claude/settings.json",
    "scripts/.claude/notes.md",
    "scripts/.hidden/notes.md",
    "evals/new_module.py",
    ".claude/agents/new_agent.md",
    ".claude",  # a file named .claude
    "src/.claude",
    # a folder named like a free file, or like a starred free pattern, is held by the gate and has to be owned
    "evals/x.md/paid.py",
    "evals/sub/notes.md/run.py",
    "scripts/a.md/pr_gate_helper.py",
    "infra/gcp/README.md/main.tf",
    "evals/recordings/a.json/evil.py",
    "evals/harness.py/x.py",
    "scripts/red_test_check.py/__main__.py",
    ".github/workflows/ci.yml/x",
    # a file named like an owned folder (the owned lines carry no trailing slash, so they cover a file too)
    "scripts",
    "evals",
    "infra",
    ".github/workflows",
    ".github/actions",
    "src/operon/clients",
    "src/operon/core/settings",
    "src/operon/agent/backends/model_adapter/transports",
    "tests/ci/test_pr_gate",
)


def _folder_named_like_each_ownerless_literal_line() -> list[str]:
    """One sample per literal ownerless line of the real CODEOWNERS file: a folder with that name and a file inside."""
    samples = []
    for pattern, owners, _regex in _codeowners_rules():
        if not owners and pattern.startswith("/") and not pattern.endswith("/") and not set(pattern) & set("*?"):
            samples.append(pattern.lstrip("/") + "/x.py")
    return samples


def test_codeowners_owns_a_new_file_under_every_needs_vickey_rule() -> None:
    """KAN-343: a future needs-vickey row is covered with no edit here; the owners file has to catch up or this fails."""
    samples = _sample_new_paths()
    assert len(samples) >= len([r for r in gate.CLASS_RULES if r.kind == "paid"])
    folders = _folder_named_like_each_ownerless_literal_line()
    assert len(folders) >= 14, folders  # the free files of section 2, so the generator cannot find nothing
    everything = (*samples, *CODEOWNERS_EXTRA_SAMPLES, *folders)
    for path in everything:
        assert _gate_holds(path, "added"), f"the sample {path} is not needs-vickey, so this test would pass for nothing"
    for reference in (False, True):
        rules = _codeowners_rules(reference=reference)
        for path in everything:
            assert _is_owned(path, rules), (
                f"{path} is needs-vickey in the gate but .github/CODEOWNERS does not own it (reference reading: {reference})"
            )


def _guarded_names() -> dict[str, str]:
    """Every directory or file name in an owned CODEOWNERS line or a paid gate pattern, by its folded spelling."""
    names: dict[str, str] = {}
    patterns = [pattern for pattern, owners, _regex in _codeowners_rules() if owners]
    patterns += [rule.pattern for rule in gate.CLASS_RULES if rule.kind == "paid"]
    for pattern in patterns:
        for part in pattern.strip("/").split("/"):
            if part and not set(part) & set("*?"):
                names.setdefault(part.casefold(), part)
    return names


CASE_GUARDED_NAMES = _guarded_names()


def _git_tracked_paths() -> list[str]:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
    return [p for p in out.decode("utf-8").split("\0") if p]


def _case_variant_paths(paths: list[str], guarded: dict[str, str] | None = None) -> list[str]:
    """Paths with a part that folds to a guarded name but is spelled differently (the gate folds case, GitHub does not)."""
    names = CASE_GUARDED_NAMES if guarded is None else guarded
    return [path for path in paths if any(names.get(part.casefold(), part) != part for part in path.split("/"))]


def test_the_case_variant_helper_finds_variants_and_only_variants() -> None:
    found = _case_variant_paths(
        [".Claude/settings.json", "src/Scripts/x.py", "EVALS/a.py", "a/.GitHub/b", "docs/codeowners", ".MCP.json", "scripts/ok.py", ".claude/a", ".github/CODEOWNERS"]
    )
    assert found == [".Claude/settings.json", "src/Scripts/x.py", "EVALS/a.py", "a/.GitHub/b", "docs/codeowners", ".MCP.json"]
    deeper = [
        "src/Operon/core/settings.py",
        "SRC/operon/clients/a.py",
        ".github/Workflows/x.yml",
        "tests/CI/test_pr_gate.py",
        "docs/Verifier-app.md",
        "Docs/CODEOWNERS",
    ]
    assert _case_variant_paths(deeper) == deeper
    assert _case_variant_paths(["src/operon/core/settings.py", "tests/ci/test_pr_gate.py", "docs/verifier-app.md"]) == []


def test_no_tracked_path_is_a_case_variant_of_a_guarded_name() -> None:
    """KAN-343: Scripts/x is needs-vickey in the gate but unowned by CODEOWNERS, so no such path may be tracked."""
    assert _case_variant_paths(_git_tracked_paths()) == []


def test_no_root_or_docs_codeowners_file_is_tracked() -> None:
    """GitHub reads .github/CODEOWNERS first only while CODEOWNERS and docs/CODEOWNERS are absent (KAN-343)."""
    tracked = set(_git_tracked_paths())
    assert ".github/CODEOWNERS" in tracked
    assert not tracked & {"CODEOWNERS", "docs/CODEOWNERS"}


@pytest.mark.skipif(sys.platform == "win32", reason="runs the gate's bash steps")
@pytest.mark.parametrize("job", ["start-main-ci", "start-updated-checks"])
def test_gate_dispatches_only_missing_full_runs(job: str) -> None:
    import os
    import shutil

    if not shutil.which("jq") or not shutil.which("bash"):
        pytest.skip("needs bash and jq")
    branch = "main" if job == "start-main-ci" else "feature/test"
    script = _wf()["jobs"][job]["steps"][0]["run"]
    fake = r"""
    gh() {
      case "$*" in
        "api "*"/actions/"*)
          # The server filters by the query, so a lookup that drops a filter finds nothing here.
          if [ "${2#*\?}" = "$PR_QUERY" ]; then echo "$PR_RUNS"; [ "$FAIL" != pr ]; return; fi
          [ "${2#*\?}" = "$QUERY" ] || { echo "unexpected lookup: $2" >&2; return 2; }
          echo "$RUNS"; [ "$FAIL" != runs ] ;;
        "api "*) echo "$TIP"; [ "$FAIL" != sha ] ;;
        "workflow run "*) echo "$3" ;;
        *) exit 2 ;;
      esac
    }
    """

    def dispatch(event="workflow_dispatch", conclusion="success", sha=HEAD, ref=branch, tip=HEAD, status="completed", empty=False, fail="", pr=None):
        run = dict(head_sha=sha, head_branch=ref, event=event, status=status, conclusion=conclusion)
        runs = json.dumps({"workflow_runs": [] if empty else [run]})
        pr_run = dict(head_sha=HEAD, head_branch=branch, event="pull_request", status="completed", conclusion="success")
        pr_runs = json.dumps({"workflow_runs": [] if pr is None else [{**pr_run, **pr}]})
        query = f"branch=main&head_sha={tip}" if branch == "main" else f"event=workflow_dispatch&head_sha={HEAD}"
        env = dict(os.environ, REPO="o/r", UPDATED=f"5:{HEAD}:{OLD}:{branch}", TIP=tip, RUNS=runs, FAIL=fail, QUERY=query)
        env.update(PR_RUNS=pr_runs, PR_QUERY=f"event=pull_request&head_sha={HEAD}")
        return subprocess.check_output(["bash", "-ec", fake + script], env=env, text=True).splitlines()

    assert "ci.yml" not in dispatch()
    assert "ci.yml" not in dispatch(status="queued", conclusion=None)
    assert "ci.yml" not in dispatch(status="in_progress", conclusion=None)
    assert "ci.yml" in dispatch(conclusion="failure")
    assert "ci.yml" in dispatch(conclusion="cancelled")
    assert "ci.yml" in dispatch(fail="runs")  # the fake still prints a matching run, then exits non-zero
    assert "ci.yml" in dispatch(empty=True)
    assert "ci.yml" in dispatch(sha=OLD)
    assert "ci.yml" in dispatch(ref="another")
    assert "ci.yml" in dispatch(event="pull_request")
    if branch == "main":
        assert "ci.yml" not in dispatch(event="push")
        assert "ci.yml" in dispatch(fail="sha")
    else:
        assert dispatch() == ["security.yml", "red-test.yml"]
        assert dispatch(tip=OLD) == [f"Skipping superseded head {HEAD}"]
        assert dispatch(tip=OLD, fail="sha") == ["security.yml", "red-test.yml"]
        # A person's push has its own PR runs: none of the three workflows is dispatched.
        every = ["ci.yml", "security.yml", "red-test.yml"]
        covered = [f"PR checks already cover {HEAD}"]
        for running in ({}, {"status": "queued", "conclusion": None}, {"status": "in_progress", "conclusion": None}):
            assert dispatch(empty=True, pr=running) == covered, running
        for other in (
            {"conclusion": "action_required"},
            {"conclusion": "cancelled"},
            {"conclusion": "failure"},
            {"head_sha": OLD},
            {"head_branch": "another"},
            {"event": "workflow_dispatch"},
        ):
            assert dispatch(empty=True, pr=other) == every, other
        assert dispatch(empty=True, pr={}, fail="pr") == every  # the fake prints a matching run, then exits non-zero
