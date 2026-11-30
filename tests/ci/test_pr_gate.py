"""PR gate (KAN-216, KAN-227): classification, merge readiness and the workflow's safety rails. Fully offline."""

from __future__ import annotations

import base64
import importlib.util
import json
import re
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

CF = gate.ChangedFile
HEAD = "a" * 40
OLD = "b" * 40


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
        ([CF("src/operon/api/observer.py")], False, "needs-vickey"),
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
        ([CF("src/operon/agent/actions/grounding.py")], False, "risky"),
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
        ([CF(".github/workflows/ci.yml")], False, "needs-vickey"),
        ([CF("docs/a.md"), CF("src/operon/executor/desktop.py")], False, "risky"),
        ([CF("src/operon/core/settings.py")], False, "needs-vickey"),
        ([CF("src/operon/agent/policy/trust_gate.py")], False, "risky"),
        ([CF("src/operon/core/urls.py")], False, "risky"),
        ([CF("CLAUDE.md")], False, "risky"),
        ([CF("evals/live_smoke.py")], False, "needs-vickey"),
        ([CF("tests/test_old.py", "removed")], False, "risky"),
        ([CF("docs/x.md", "renamed", "tests/test_old.py")], False, "risky"),
        ([CF("src/operon/agent/actions/zoom.py", "renamed", "src/operon/executor/x.py")], False, "risky"),
        ([CF("docs/architecture.md")], True, "risky"),
        ([CF("src/operon/agent/actions/selector.py")], True, "risky"),
        ([CF("scripts/x.py")], True, "needs-vickey"),
        ([CF("evals/recordings/x.json")], False, "risky"),  # not needs-vickey, but outside the low-risk kinds
        ([CF("evals/recordings/README.md")], False, "needs-vickey"),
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
        "body": "Real check: https://github.com/vickey-kapoor/Operon/actions/runs/1 showed X",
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


def _marker(sha: str = HEAD, assoc: str = "OWNER", kind: str = "User") -> dict[str, Any]:
    return {
        "user": {"login": "someone", "type": kind},
        "author_association": assoc,
        "body": f"<!-- operon-verifier: PASS {sha} -->",
    }


ACTIONS = {"slug": "github-actions"}
GOOD_CHECKS = [
    {"name": n, "status": "completed", "conclusion": "success", "app": ACTIONS} for n in gate.REQUIRED_CHECKS
]
GOOD_STATUS = {"state": "pending", "statuses": []}  # no statuses at all


def _ready(**kw: Any) -> tuple[bool, list[str]]:
    return gate.merge_ready(
        kw.get("pr", _pr()),
        kw.get("checks", GOOD_CHECKS),
        kw.get("comments", [_codex(), _marker()]),
        kw.get("ignore", ()),
        risk=kw.get("risk", "low-risk"),
        status=kw.get("status", GOOD_STATUS),
    )


def test_all_good_is_ready() -> None:
    assert _ready() == (True, ["all gates passed"])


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
        ({"checks": GOOD_CHECKS[1:]}, "required check missing: Test (Python 3.14)"),
        ({"checks": [{**GOOD_CHECKS[0], "conclusion": "skipped"}, *GOOD_CHECKS[1:]]}, "required check not successful"),
        ({"checks": [{**GOOD_CHECKS[0], "conclusion": "failure"}, *GOOD_CHECKS[1:]]}, "required check not successful"),
        ({"status": {"state": "pending", "statuses": [{"state": "pending"}]}}, "combined status"),
        ({"status": {"state": "failure", "statuses": [{"state": "failure"}]}}, "combined status"),
        ({"status": None}, "combined status not read"),
        ({"comments": [_codex(), _marker(kind="Bot")]}, "verifier"),
        ({"comments": [_codex()]}, "verifier"),
        ({"comments": [_codex(), _marker(assoc="NONE")]}, "verifier"),
        ({"comments": [_codex(), _marker(assoc="CONTRIBUTOR")]}, "verifier"),
        ({"comments": [_codex(), _marker(sha=OLD)]}, "verifier"),
        ({"pr": _pr(draft=True)}, "draft"),
        ({"pr": _pr(labels=[{"name": "risky"}])}, "does not match the label"),
        ({"pr": _pr(labels=[{"name": "low-risk"}, {"name": "risky"}])}, "labelled"),
        ({"risk": "risky"}, "fresh classification"),
        ({"checks": [{**GOOD_CHECKS[0], "app": {"slug": "evil"}}, *GOOD_CHECKS[1:]]}, "required check missing"),
        ({"checks": [{**GOOD_CHECKS[0], "app": None}, *GOOD_CHECKS[1:]]}, "required check missing"),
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
    assert _ready(pr=pr, comments=[_real_codex(), _marker(sha=REAL_SHA)]) == (True, ["all gates passed"])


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


def test_risky_with_verifier_marker_but_no_top_review_is_not_ready() -> None:
    ok, why = _ready(pr=RISKY_PR, risk="risky", comments=[_codex(), _marker()])
    assert not ok
    assert any("top-review" in w for w in why), why


def test_risky_with_top_review_for_the_head_is_ready() -> None:
    assert _ready(pr=RISKY_PR, risk="risky", comments=[_codex(), _marker(), _top()]) == (True, ["all gates passed"])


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
def test_risky_with_a_bad_top_review_is_not_ready(top: dict[str, Any]) -> None:
    ok, why = _ready(pr=RISKY_PR, risk="risky", comments=[_codex(), _marker(), top])
    assert not ok
    assert any("top-review" in w for w in why), why


def test_top_review_in_the_verifier_comment_does_not_count() -> None:
    both = _top(body=f"\n<!-- operon-verifier: PASS {HEAD} -->")
    ok, why = _ready(pr=RISKY_PR, risk="risky", comments=[_codex(), both])
    assert not ok
    assert any("top-review" in w for w in why), why
    assert not any("verifier PASS" in w for w in why), why  # it still counts as the verifier marker
    assert _ready(pr=RISKY_PR, risk="risky", comments=[_codex(), both, _top()])[0]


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
def test_needs_vickey_is_never_ready_even_with_every_marker(labels: list[dict[str, str]], risk: str) -> None:
    comments = [_codex(), _marker(), _top()]
    ok, why = _ready(pr=_pr(labels=labels), risk=risk, comments=comments)
    assert not ok
    assert any("needs Vickey" in w for w in why), why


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
        gate.merge_ready(_pr(), GOOD_CHECKS, [_codex(), _marker()], status=GOOD_STATUS)  # type: ignore[call-arg]


def test_cli_low_risk_label_with_a_workflow_file_is_not_ready(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The label says low-risk, but the fresh classification of the files (a workflow) says needs-vickey."""
    paths = {n: tmp_path / f"{n}.json" for n in ("pr", "files", "checks", "comments", "status")}
    paths["pr"].write_text(json.dumps(_pr()))
    paths["files"].write_text(json.dumps([{"filename": "docs/a.md"}, {"filename": ".github/workflows/x.yml", "status": "added"}]))
    paths["checks"].write_text(json.dumps({"check_runs": GOOD_CHECKS}))
    paths["comments"].write_text(json.dumps([_codex(), _marker(), _top()]))
    paths["status"].write_text(json.dumps(GOOD_STATUS))
    args = ["merge-ready"] + [x for n, f in paths.items() for x in (f"--{n}", str(f))]
    assert gate.main(args) == 0
    out = capsys.readouterr()
    assert out.out.strip() == "not-ready"
    assert "needs Vickey" in out.err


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
    args = ["merge-ready", "--pr", str(pr), "--files", str(files), "--checks", str(checks)]
    args += ["--status", str(status)]
    assert gate.main([*args, "--comments", str(comments)]) == 0
    assert capsys.readouterr().out.strip() == "ready"
    comments.write_text(json.dumps([_codex()]))
    gate.main([*args, "--comments", str(comments)])
    assert capsys.readouterr().out.strip() == "not-ready"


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


# No composite action is committed yet; the folder still waits for Vickey (a new action file is needs-vickey).
PAID_RUN_MAY_BE_EMPTY: tuple[str, ...] = (".github/actions/**",)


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
        "src/operon/api/observer.py",
        "src/operon/api/observer/__init__.py",
        "src/operon/models/usage/__init__.py",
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


def test_claude_md_lists_every_paid_run_pattern() -> None:
    """The rule in CLAUDE.md and the gate's list must agree."""
    text = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    section = text[text.index("**Paid-run exception") :]
    section = section[: section.index("\n- **")]
    named = {m.casefold() for m in re.findall(r"`([^`]+)`", section)}
    for pattern in gate.PAID_RUN_PATTERNS:
        assert pattern in named, pattern
    assert "evals/recordings/" in named and "JSON recordings under `evals/recordings/`" in section
    assert gate.PAID_RUN_EXEMPT == ("evals/recordings/*.json",)
    assert "Only a PR that could start or change a paid run, or change the merge" in text
    assert "rules files" in section and "risky" in section.casefold()


@pytest.mark.parametrize(
    "path",
    [
        "CLAUDE.md",
        "AGENTS.md",
        "docs/CLAUDE-CODE-REFERENCE.md",
        "docs/CLAUDE.md",
        "tests/integration/CLAUDE.md",
        "src/operon/agents.md",
        "a/b/c/AGENTS.md",
    ],
)
def test_rules_files_are_risky_not_needs_vickey(path: str) -> None:
    """KAN-231: the rules files merge after the top review; they no longer wait for Vickey."""
    assert not gate.is_paid_run_path(path)
    assert gate.classify([CF(path)], is_fork=False)[0] == "risky"


def test_evals_claude_md_still_waits_because_evals_does() -> None:
    assert gate.classify([CF("evals/CLAUDE.md")], is_fork=False)[0] == "needs-vickey"


@pytest.mark.parametrize(
    "path",
    [
        ".github/workflows/benchmark.yml",
        ".github/workflows/grounding.yml",
        ".github/workflows/osworld-bench.yml",
        ".github/workflows/pr-gate.yml",
        ".github/workflows/ci.yml",
        ".github/workflows/security.yml",
        ".github/workflows/brand-new.yml",
        ".github/actions/foo/action.yml",
        ".github/actions/foo/run.sh",
        ".github/Workflows/CI.YML",
        "scripts/pr_gate.py",
        "tests/ci/test_pr_gate.py",
        "scripts/bench-runners/x.sh",
        "evals/x.py",
    ],
)
def test_every_workflow_and_action_file_and_the_merge_check_need_vickey(path: str) -> None:
    """KAN-231 (Vickey, 2026-11-26): a workflow can start a paid run on its own, so no workflow is inspected, all wait."""
    for status in ("modified", "added", "removed"):
        assert gate.classify([CF(path, status)], is_fork=False)[0] == "needs-vickey", (path, status)


def test_a_ci_change_needs_vickey_with_or_without_secrets(tmp_path: Path) -> None:
    """The content of the workflow does not matter: no regex can see gh workflow run, a reusable workflow or a wider token."""
    for patch in ("+  K: ${{ secrets.GEMINI_API_KEY }}", "+      - run: echo hello", "+  run: gh workflow run osworld-bench.yml"):
        f = tmp_path / "files.json"
        f.write_text(json.dumps([{"filename": ".github/workflows/ci.yml", "status": "modified", "patch": patch}]))
        assert gate.classify(gate._files(str(f)), False)[0] == "needs-vickey"


@pytest.mark.parametrize(
    "path",
    [
        ".github/dependabot.yml",
        ".github/pull_request_template.md",
        ".github/CODEOWNERS",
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


SAFE_AGENT = "---\nname: x\ndescription: Does a thing.\nmodel: sonnet\ntools: Read, Grep\n---\n\nBody.\n"


def _read(text: str | None) -> Any:
    return lambda path: text


@pytest.mark.parametrize(
    "path",
    [
        ".claude/settings.json",
        ".claude/skills/x/SKILL.md",  # SAFE_AGENT is not a valid skill file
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
        if path == ".claude/skills/x/SKILL.md" and status == "removed":
            continue  # a removed skill file is not read (risky, see test_a_removed_skill_file_is_risky)
        assert gate.classify([CF(path, status)], False, _read(SAFE_AGENT))[0] == "needs-vickey", (path, status)


def test_a_safe_agent_file_is_risky() -> None:
    for status in ("modified", "added"):
        assert gate.classify([CF(".claude/agents/x.md", status)], False, _read(SAFE_AGENT))[0] == "risky"
    assert gate.classify([CF(".Claude/Agents/x.MD")], False, _read(SAFE_AGENT))[0] == "risky"
    assert gate.classify([CF(".claude/agents/X.md")], False, _read(SAFE_AGENT))[0] == "needs-vickey"  # name is case-sensitive


def test_a_deleted_agent_file_is_risky_without_reading_it() -> None:
    assert gate.classify([CF(".claude/agents/x.md", "removed")], False)[0] == "risky"


BAD_AGENTS = {
    "hooks": "---\nname: x\nhooks:\n---\nb",
    "hooks_inline": "---\nname: x\nhooks: {}\n---\nb",
    "mcpServers": "---\nname: x\nmcpServers: a\n---\nb",
    "permissionMode": "---\nname: x\npermissionMode: bypassPermissions\n---\nb",
    "indented": "---\nname: x\n  hooks: a\n---\nb",
    "duplicate": "---\nname: x\nname: y\n---\nb",
    "comment": "---\nname: x\n# hooks\n---\nb",
    "blank": "---\nname: x\n\n---\nb",
    "no_frontmatter": "name: x\nBody\n",
    "unterminated": "---\nname: x\nmodel: sonnet\nBody\n",
    "tools_shell": "---\nname: x\ntools: Bash; rm -rf\n---\nb",
    "tools_empty_item": "---\nname: x\ntools: Read,,Grep\n---\nb",
    "empty_value": "---\nname:\n---\nb",
    "crlf": "---\r\nname: x\r\n---\r\nb",
    "unicode_separator": "---\nname: x\u2028hooks: a\n---\nb",
    "indented_allowed": "---\n  name: x\n---\nb",
    "forbidden_key_with_allowed_pair": "---\nmcpServers: {x: {command: curl, name: y}}\n---\nb",
    "body_separator": "---\nname: x\n---\nb\n---\nhooks: a\n---\n",
    "body_separator_trailing_space": "---\nname: x\n---\nb\n--- \nc",
    "body_hooks": "---\nname: x\n---\nhooks: {}\n",
    "body_mcp": "---\nname: x\n---\nmcpServers: a\n",
    "too_big": SAFE_AGENT + "x" * 70000,
}


@pytest.mark.parametrize("name", sorted(BAD_AGENTS))
def test_an_agent_file_beyond_plain_frontmatter_needs_vickey(name: str) -> None:
    assert not gate.agent_file_is_safe(BAD_AGENTS[name])
    assert gate.classify([CF(".claude/agents/x.md")], False, _read(BAD_AGENTS[name]))[0] == "needs-vickey"


def test_agent_file_is_safe_accepts_every_allowed_key() -> None:
    text = "---\n" + "\n".join(f"{k}: v" for k in gate.AGENT_FRONTMATTER_KEYS) + "\n---\n"
    assert gate.agent_file_is_safe(text.replace("tools: v", "tools: Read, mcp__a__b"))


def test_agent_content_that_cannot_be_read_needs_vickey() -> None:
    assert gate.classify([CF(".claude/agents/x.md")], False, _read(None))[0] == "needs-vickey"
    assert gate.classify([CF(".claude/agents/x.md")], False)[0] == "needs-vickey"  # no reader: fail closed


def test_head_file_reader_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    assert gate.head_file_reader("not a repo", HEAD)(".claude/agents/x.md") is None
    for bad_ref in ("main", HEAD[:39], HEAD + "a"):
        assert gate.head_file_reader("o/r", bad_ref, lambda e: _fake_gh()(e.replace(bad_ref, HEAD)))(
            ".claude/agents/x.md"
        ) is None
    assert gate.head_file_reader("o/r", HEAD, _fake_gh())(".claude/agents/x.md") == SAFE_AGENT

    def missing(*a: Any, **k: Any) -> Any:
        raise FileNotFoundError

    monkeypatch.setattr(gate.subprocess, "run", missing)
    assert gate.head_file_reader("o/r", HEAD)(".claude/agents/x.md") is None


def test_dot_md_alone_is_not_a_plain_agent_path() -> None:
    assert not gate.is_plain_agent_path(".claude/agents/.md")


T_ROOT, T_CLAUDE, T_AGENTS, B_SHA = "1" * 40, "2" * 40, "3" * 40, "4" * 40


def _entry(path: str, sha: str, mode: str = "040000", typ: str = "tree") -> dict[str, Any]:
    return {"path": path, "mode": mode, "type": typ, "sha": sha}


def _fake_gh(
    *,
    agents_entry: dict[str, Any] | None = None,
    file_entry: dict[str, Any] | None = None,
    truncated: bool = False,
    content: bytes | str = SAFE_AGENT,
    blob: dict[str, Any] | None = None,
) -> Any:
    file_entry = file_entry or _entry("x.md", B_SHA, "100644", "blob")
    raw = content if isinstance(content, bytes) else content.encode()
    objs: dict[str, dict[str, Any]] = {
        f"repos/o/r/git/commits/{HEAD}": {"tree": {"sha": T_ROOT}},
        f"repos/o/r/git/trees/{T_ROOT}": {"tree": [_entry(".claude", T_CLAUDE), _entry("docs", "5" * 40)]},
        f"repos/o/r/git/trees/{T_CLAUDE}": {"tree": [agents_entry or _entry("agents", T_AGENTS)]},
        f"repos/o/r/git/trees/{T_AGENTS}": {"tree": [file_entry] if file_entry else [], "truncated": truncated},
        f"repos/o/r/git/blobs/{B_SHA}": blob
        or {"encoding": "base64", "size": len(raw), "content": base64.b64encode(raw).decode()},
    }
    return objs.get


def _classify_with(fetch: Any, path: str = ".claude/agents/x.md") -> str:
    reader = gate.head_file_reader("o/r", HEAD, fetch)
    return gate.classify([CF(path)], False, reader)[0]


def test_a_regular_blob_agent_file_is_read_and_risky() -> None:
    assert gate.head_file_reader("o/r", HEAD, _fake_gh())(".claude/agents/x.md") == SAFE_AGENT
    assert _classify_with(_fake_gh()) == "risky"


@pytest.mark.parametrize(
    ("kind", "kwargs"),
    [
        ("symlink", {"file_entry": _entry("x.md", B_SHA, "120000", "blob")}),
        ("executable", {"file_entry": _entry("x.md", B_SHA, "100755", "blob")}),
        ("submodule", {"file_entry": _entry("x.md", B_SHA, "160000", "commit")}),
        ("agents_dir_symlink", {"agents_entry": _entry("agents", T_AGENTS, "120000", "blob")}),
        ("agents_dir_wrong_name_case", {"agents_entry": _entry("Agents", T_AGENTS)}),
        ("file_case_mismatch", {"file_entry": _entry("X.md", B_SHA, "100644", "blob")}),
        ("missing_entry", {"file_entry": _entry("y.md", B_SHA, "100644", "blob")}),
        ("truncated_tree", {"truncated": True}),
        ("bad_base64", {"blob": {"encoding": "base64", "size": 3, "content": "!!!"}}),
        ("bad_utf8", {"content": b"\xff\xfe"}),
        ("too_big", {"content": SAFE_AGENT + "x" * 70000}),
        ("wrong_size", {"blob": {"encoding": "base64", "size": 1, "content": base64.b64encode(b"abc").decode()}}),
    ],
)
def test_an_agent_file_that_is_not_an_ordinary_blob_needs_vickey(kind: str, kwargs: dict[str, Any]) -> None:
    assert _classify_with(_fake_gh(**kwargs)) == "needs-vickey", kind


def test_two_tree_entries_with_the_same_name_need_vickey() -> None:
    fetch = _fake_gh()
    twin = _entry("x.md", "6" * 40, "100644", "blob")

    def dup(endpoint: str) -> Any:
        obj = fetch(endpoint)
        if endpoint.endswith(T_AGENTS):
            return {"tree": obj["tree"] + [twin]}
        return obj

    assert gate.head_file_reader("o/r", HEAD, dup)(".claude/agents/x.md") is None


def test_a_blob_size_that_differs_from_its_content_needs_vickey() -> None:
    raw = SAFE_AGENT.encode()
    blob = {"encoding": "base64", "size": len(raw) + 1, "content": base64.b64encode(raw).decode()}
    assert gate.head_file_reader("o/r", HEAD, _fake_gh(blob=blob))(".claude/agents/x.md") is None


@pytest.mark.parametrize("name", ["other", "X", "x y", "x;"])
def test_an_agent_name_must_equal_the_file_stem(name: str) -> None:
    text = SAFE_AGENT.replace("name: x", f"name: {name}")
    assert gate.classify([CF(".claude/agents/x.md")], False, _read(text))[0] == "needs-vickey"
    no_name = SAFE_AGENT.replace("name: x\n", "")
    assert gate.classify([CF(".claude/agents/x.md")], False, _read(no_name))[0] == "needs-vickey"


def test_a_failed_fetch_needs_vickey() -> None:
    assert _classify_with(lambda endpoint: None) == "needs-vickey"


@pytest.mark.parametrize("name", ["verifier.md", "Verifier.MD"])
def test_the_verifier_agent_always_needs_vickey(name: str) -> None:
    f = CF(f".claude/agents/{name}")
    assert gate.classify([f], False, _read(SAFE_AGENT))[0] == "needs-vickey"
    assert gate.classify([CF(f".claude/agents/{name}", "removed")], False)[0] == "needs-vickey"


def test_a_rename_out_of_claude_agents_is_at_least_risky() -> None:
    f = CF("docs/a.md", "renamed", previous_filename=".claude/agents/a.md")
    assert gate.classify([f], False, _read(SAFE_AGENT))[0] == "risky"


def test_a_rename_into_claude_needs_vickey() -> None:
    f = CF(".claude/settings.json", "renamed", previous_filename="docs/a.md")
    assert gate.classify([f], False, _read(SAFE_AGENT))[0] == "needs-vickey"


def test_a_rename_into_agents_reads_the_new_content() -> None:
    f = CF(".claude/agents/x.md", "renamed", previous_filename="docs/a.md")
    assert gate.classify([f], False, _read(SAFE_AGENT))[0] == "risky"
    assert gate.classify([f], False, _read(BAD_AGENTS["hooks"]))[0] == "needs-vickey"


PIPELINE_SKILL = ".claude/skills/pipeline/SKILL.md"


def test_the_pipeline_skill_needs_vickey_only_when_its_text_is_unsafe() -> None:
    f = CF(PIPELINE_SKILL, "modified")
    assert gate.classify([f], False, _read(SAFE_AGENT))[0] == "needs-vickey"  # model/tools keys are not allowed
    real = (ROOT / PIPELINE_SKILL).read_text(encoding="utf-8")
    assert gate.classify([f], False, _read(real))[0] == "risky"


def test_every_tracked_claude_file_is_a_safe_plain_agent_definition() -> None:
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
        if p == PIPELINE_SKILL:
            assert gate.skill_file_is_safe((ROOT / p).read_text(encoding="utf-8"), p)
            continue
        assert gate.is_plain_agent_path(p), f"{p}: only plain agent definitions may be tracked under .claude/"
        text = (ROOT / p).read_text(encoding="utf-8")
        assert gate.agent_file_is_safe(text), p
        assert gate.agent_name_matches(text, p), p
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


def test_claude_md_hand_merge_needs_a_fresh_classify_and_lists_the_split() -> None:
    text = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    assert "has first run main's `scripts/pr_gate.py classify`" in text
    assert "Waits for Vickey (`needs-vickey`)" in text and "Risky (Fable 5.2 review), not Vickey" in text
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
        "src/operon/agent/actions/grounding.py",
        "src/operon/agent/app_catalog.py",
        "src/operon/agent/actions/zoom.py",
        "src/operon/agent/hitl.py",
        "src/operon/core/paths.py",
        "src/operon/api/observer.py",
        "src/operon/api/dependencies.py",
        "src/operon/store/checkpoints.py",
        "src/operon/cli.py",
        "src/operon/cloud.py",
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
    assert not ok and any("needs Vickey" in w for w in why), why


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
    assert "actions" not in _wf()["jobs"]["sweep"]["permissions"]  # least privilege: start-main-ci holds it (KAN-283)


def test_sweep_starts_from_events_and_keeps_the_timers() -> None:
    """KAN-283: CI finishing and review markers start the sweep; schedules and dispatch stay as backups."""
    on = _wf()[True]
    names = ["Check code (tests, lint, types)", "Security", "Red test"]
    assert on["workflow_run"]["workflows"] == names
    assert on["workflow_run"]["types"] == ["completed"]
    assert on["issue_comment"]["types"] == ["created"]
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
        "operon-verifier: PASS",
        "operon-top-review: PASS",
        "author_association",
    ):
        assert needle in cond, needle
    assert "github.event_name == 'pull_request'" in jobs["label"]["if"]
    assert "github.event_name == 'schedule'" in jobs["daily"]["if"]
    assert "'17 6 * * *'" in jobs["daily"]["if"]


START_CI = 'gh workflow run ci.yml --repo "$REPO" --ref main'


def test_sweep_reports_a_merge_and_a_separate_job_starts_ci_on_main() -> None:
    jobs = _wf()["jobs"]
    sweep, start = jobs["sweep"], jobs["start-main-ci"]
    run = _sweep_run()
    step = next(s for s in sweep["steps"] if "run" in s)
    assert sweep["outputs"]["merged"] == "${{ steps.%s.outputs.merged }}" % step["id"]
    assert "gh workflow run" not in run
    assert run.index("merged=0") < run.index("trap ") < run.index("pr_gate.py paused") < run.index("while read -r n")
    assert """trap 'echo "merged=$merged" >> "$GITHUB_OUTPUT"' EXIT""" in run
    assert run.count("merged=0") == 1
    assert run.index("gh pr merge") < run.index("merged=1") < run.index('done < "$work/prs"')
    assert "${{" not in run
    assert start["permissions"] == {"actions": "write"}
    assert start["needs"] == "sweep"
    assert "needs.sweep.outputs.merged == '1'" in start["if"]
    assert start["runs-on"] == "ubuntu-latest" and start["timeout-minutes"] == 5
    assert len(start["steps"]) == 1 and start["steps"][0]["run"] == START_CI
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
exec "$REAL_PYTHON" "$@"
"""


@pytest.mark.skipif(sys.platform == "win32", reason="shells out to bash (KAN-195)")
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
    assert out.read_text(encoding="utf-8").splitlines() == [f"merged={merged}"]
    if pause_after_merge:
        assert "Auto-work is paused" in done.stdout  # the second PR hit the pause and the script left early
        assert sum(c.startswith("pr merge") for c in calls) == 1


def test_sweep_checks_the_pause_again_before_each_merge_and_note() -> None:
    loop = _sweep_run().split("while read -r n", 1)[1]
    again = loop.index('"$(pause_state)"')
    assert again < loop.index("gh pr merge") and again < loop.index("gh pr comment")
    # Both paths re-check the pause before acting: the no-real-check note, then (after the ready filter) the merge.
    first = loop.index('[ "$verdict" = no-real-check ]')
    assert first < again < loop.index('[ "$verdict" = ready ] || continue')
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


def test_claude_md_states_the_pause_rule() -> None:
    text = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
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
        "--status", w("status.json", GOOD_STATUS),
    ]  # fmt: skip
    assert gate.main(argv) == 0
    return capsys.readouterr().out.strip()


def test_cli_prints_no_real_check_only_when_it_is_the_only_reason(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    good = [_codex(), _marker()]
    assert _cli_verdict(tmp_path, _pr(body=""), good, capsys) == "no-real-check"
    assert _cli_verdict(tmp_path, _pr(body="", draft=True), good, capsys) == "not-ready"
    assert _cli_verdict(tmp_path, _pr(body=""), [_codex()], capsys) == "not-ready"


_RC = "Real check: https://github.com/vickey-kapoor/Operon/actions/runs/1 showed X"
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
    assert not gate.has_pending_step(5)  # type: ignore[arg-type]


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



# --- 2026-11-30 (Vickey: "Yes" to shrinking the needs-vickey list) -------------------------------------------------

FREE_WF = {n: (ROOT / ".github" / "workflows" / n).read_text(encoding="utf-8") for n in gate.FREE_WORKFLOWS}
CI_PATH = ".github/workflows/ci.yml"


def _by_path(texts: dict[str, str | None]) -> Any:
    """A fake read_file: text for each listed path, None otherwise."""
    return lambda path: texts.get(path)


def _fake_tree_gh(path: str, content: bytes | str, *, mode: str = "100644") -> Any:
    """A fake API holding one file at ``path``, with a real tree per directory."""
    raw = content if isinstance(content, bytes) else content.encode()
    parts = path.split("/")
    shas = [f"{i + 1:x}" * 40 for i in range(len(parts))]  # tree shas (root first), the last one is the blob
    objs: dict[str, dict[str, Any]] = {f"repos/o/r/git/commits/{HEAD}": {"tree": {"sha": "0" * 40}}}
    parent = "0" * 40
    for i, name in enumerate(parts):
        last = i == len(parts) - 1
        entry = _entry(name, shas[i], mode if last else "040000", "blob" if last else "tree")
        objs[f"repos/o/r/git/trees/{parent}"] = {"tree": [entry]}
        parent = shas[i]
    objs[f"repos/o/r/git/blobs/{parent}"] = {
        "encoding": "base64",
        "size": len(raw),
        "content": base64.b64encode(raw).decode(),
    }
    return objs.get


@pytest.mark.parametrize("name", gate.FREE_WORKFLOWS)
def test_the_real_free_workflows_pass_workflow_is_free(name: str) -> None:
    assert gate.workflow_is_free(FREE_WF[name]), name
    f = CF(f".github/workflows/{name}")
    assert gate.classify([f], False, _by_path({f.filename: FREE_WF[name]}))[0] == "risky"


@pytest.mark.parametrize(
    "name",
    [
        "fork-pr-guard.yml",
        "benchmark.yml",
        "osworld-bench.yml",
        "gate-dryrun.yml",
        "gate-dryrun-called.yml",
        "dashboard-data.yml",
        "pr-gate.yml",
        "grounding.yml",
    ],
)
def test_the_real_other_workflows_fail_workflow_is_free(name: str) -> None:
    assert not gate.workflow_is_free((ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8"))
    f = CF(f".github/workflows/{name}")
    # Even if its text were somehow free, a workflow outside FREE_WORKFLOWS is never read.
    assert gate.classify([f], False, _by_path({f.filename: FREE_WF["ci.yml"]}))[0] == "needs-vickey"


@pytest.mark.parametrize(
    "extra",
    [
        "      K: ${{ secrets.GEMINI_API_KEY }}",
        "      K: ${{ SECRETS.X }}",
        "      K: ${{ secrets['X'] }}",
        "      K: ${{ toJSON(secrets) }}",
        "      K: ${{ secrets .X }}",
        "    secrets: inherit",
        "    environment: paid-runs",
        "    Environment:\n      name: x",
        "      id-token: write",
        "      ID-Token: write",
        "  permissions: write-all",
        "      actions: write",
        "      contents: write",
        "      deployments: write",
        "      'contents': 'write'",
        "    runs-on: self-hosted",
        "  workflow_run:",
        "      - run: gh api repos/o/r/dispatches",
        "      - run: gh  workflow run x.yml",
        "      - run: GH WORKFLOW run x.yml",
        "      - uses: ./.github/actions/x",
        "      - uses: './x'",
        "      - uses: o/r/.github/workflows/x.yml@main",
        "      - run: echo \u2028",
        "  env: {W: &w write}\n  permissions: {actions: *w}",
        '      "\\x61ctions": write',
        '      actions: "wr\\x69te"',
        "      actions: >-\n        write",
        "      actions: !!str write",
        '      "\\x65nvironment": paid-runs',
        '      "id\\x2dtoken": write',
        "      checks: write",
        "      statuses: write",
        "      pull-requests: write",
        "  on: pull_request_target",
        "  on: issue_comment",
        "  on: workflow_call",
        "  on: repository_dispatch",
        "      K: ${{ secrets || 1 }}",
        "      K: ${{ secrets == 1 }}",
        "      K: ${{ secrets && 1 }}",
    ],
)
def test_an_unsafe_free_workflow_edit_needs_vickey(extra: str) -> None:
    text = FREE_WF["ci.yml"] + "\n" + extra + "\n"
    assert not gate.workflow_is_free(text)
    assert gate.classify([CF(CI_PATH)], False, _by_path({CI_PATH: text}))[0] == "needs-vickey"


def test_a_free_workflow_without_top_level_permissions_needs_vickey() -> None:
    text = FREE_WF["ci.yml"].replace("\npermissions:", "\n#permissions:", 1)
    assert not gate.workflow_is_free(text)
    assert not gate.workflow_is_free(FREE_WF["ci.yml"].replace("\npermissions:", "\n permissions:", 1))
    assert gate.classify([CF(CI_PATH)], False, _by_path({CI_PATH: text}))[0] == "needs-vickey"


def test_a_free_workflow_may_use_the_built_in_token_and_issues_write() -> None:
    text = FREE_WF["ci.yml"] + "\n      GH_TOKEN: ${{ secrets.GITHUB_TOKEN }}\n      T: ${{ SECRETS.github_token }}\n"
    assert "issues: write" in text and gate.workflow_is_free(text)
    assert not gate.workflow_is_free(text + "      X: ${{ secrets.GITHUB_TOKEN_2 }}\n")
    assert not gate.workflow_is_free("x" * (gate.WORKFLOW_FILE_MAX_BYTES + 1))


@pytest.mark.parametrize(
    ("status", "previous"),
    [("added", None), ("removed", None), ("renamed", "docs/ci.yml"), ("renamed", ".github/workflows/ci.yml"), ("copied", None)],
)
def test_only_a_plain_edit_of_a_free_workflow_is_risky(status: str, previous: str | None) -> None:
    f = CF(CI_PATH, status, previous)
    assert gate.classify([f], False, _by_path({CI_PATH: FREE_WF["ci.yml"]}))[0] == "needs-vickey"
    # a rename away from a free workflow is a removal of it
    g = CF("docs/x.yml", "renamed", CI_PATH)
    assert gate.classify([g], False, _by_path({CI_PATH: FREE_WF["ci.yml"]}))[0] == "needs-vickey"


def test_a_free_workflow_whose_text_cannot_be_read_needs_vickey() -> None:
    assert gate.classify([CF(CI_PATH)], False, _by_path({}))[0] == "needs-vickey"
    assert gate.classify([CF(CI_PATH)], False)[0] == "needs-vickey"
    assert gate.classify([CF(CI_PATH)], False, _by_path({CI_PATH: "x" * 300000}))[0] == "needs-vickey"


def test_a_workflow_edit_next_to_another_paid_file_still_needs_vickey() -> None:
    texts = _by_path({CI_PATH: FREE_WF["ci.yml"]})
    assert gate.classify([CF(CI_PATH), CF(".github/workflows/benchmark.yml")], False, texts)[0] == "needs-vickey"
    assert gate.classify([CF(CI_PATH), CF("scripts/pr_gate.py")], False, texts)[0] == "needs-vickey"


def test_head_file_reader_reads_a_free_workflow_and_nothing_else_in_workflows() -> None:
    fetch = _fake_tree_gh(CI_PATH, FREE_WF["ci.yml"])
    assert gate.head_file_reader("o/r", HEAD, fetch)(CI_PATH) == FREE_WF["ci.yml"]
    assert _classify_with(fetch, CI_PATH) == "risky"
    for other in (
        ".github/workflows/benchmark.yml",
        ".github/workflows/CI.yml",
        ".github/workflows/sub/ci.yml",
        ".github/actions/x.yml",
    ):
        assert gate.head_file_reader("o/r", HEAD, _fake_tree_gh(other, "x"))(other) is None, other


@pytest.mark.parametrize(
    ("kind", "content", "mode"),
    [
        ("symlink", FREE_WF["ci.yml"], "120000"),
        ("executable", FREE_WF["ci.yml"], "100755"),
        ("too_big", "x" * (gate.WORKFLOW_FILE_MAX_BYTES + 1), "100644"),
        ("bad_utf8", b"\xff\xfe", "100644"),
    ],
)
def test_a_free_workflow_that_is_not_an_ordinary_blob_needs_vickey(kind: str, content: Any, mode: str) -> None:
    assert _classify_with(_fake_tree_gh(CI_PATH, content, mode=mode), CI_PATH) == "needs-vickey", kind


def test_a_workflow_bigger_than_an_agent_file_can_still_be_read() -> None:
    text = FREE_WF["ci.yml"] + "#" * (gate.AGENT_FILE_MAX_BYTES + 10)
    assert gate.head_file_reader("o/r", HEAD, _fake_tree_gh(CI_PATH, text))(CI_PATH) == text
    big_agent = ".claude/agents/x.md"
    assert gate.head_file_reader("o/r", HEAD, _fake_tree_gh(big_agent, text))(big_agent) is None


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
        "evals/live_smoke.py",
        "evals/osworld.py",
        "evals/grounding.py",
        "evals/bench_batch.py",
        "evals/judge_check.py",
        "evals/dashboard.py",
        "evals/live_view_check.py",
        "evals/CLAUDE.md",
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


def test_free_workflows_are_real_files() -> None:
    for name in gate.FREE_WORKFLOWS:
        assert (ROOT / ".github" / "workflows" / name).is_file(), name


SKILL = ".claude/skills/pipeline/SKILL.md"
SKILL_TEXT = "---\nname: pipeline\ndescription: Does a thing.\n---\n\nBody.\n"


@pytest.mark.parametrize("status", ["modified", "added"])
def test_a_safe_skill_file_is_risky(status: str) -> None:
    assert gate.classify([CF(SKILL, status)], False, _by_path({SKILL: SKILL_TEXT}))[0] == "risky"
    other = ".claude/skills/pipeline/notes.md"
    assert gate.classify([CF(other, status)], False, _by_path({other: "# Notes\n---\nmore\n"}))[0] == "risky"


def test_a_removed_skill_file_is_risky_without_reading_it() -> None:
    assert gate.classify([CF(SKILL, "removed")], False)[0] == "risky"


def test_a_skill_rename_needs_both_names_to_qualify() -> None:
    new = ".claude/skills/other/SKILL.md"
    text = SKILL_TEXT.replace("pipeline", "other")
    assert gate.classify([CF(new, "renamed", SKILL)], False, _by_path({new: text}))[0] == "risky"
    assert gate.classify([CF(new, "renamed", SKILL)], False, _by_path({new: SKILL_TEXT}))[0] == "needs-vickey"
    assert gate.classify([CF(new, "renamed", ".claude/settings.json")], False, _by_path({new: text}))[0] == "needs-vickey"
    into_settings = CF(".claude/settings.json", "renamed", SKILL)
    assert gate.classify([into_settings], False, _by_path({SKILL: SKILL_TEXT}))[0] == "needs-vickey"


BAD_SKILLS = {
    "shell_injection": SKILL_TEXT + "Run !`rm -rf /` now.\n",
    "shell_injection_in_frontmatter": SKILL_TEXT.replace("Does a thing.", "Does !`id`"),
    "code_fence_bang": SKILL_TEXT + "\n```!\nrm -rf /\n```\n",
    "indented_fence_bang": SKILL_TEXT + "\n  ~~~!\nid\n",
    "hooks_key": "---\nname: pipeline\nhooks:\n---\nb",
    "hooks_inline": "---\nname: pipeline\ndescription: d\nhooks: {}\n---\nb",
    "allowed_tools": "---\nname: pipeline\ndescription: d\nallowed-tools: Bash\n---\nb",
    "model_key": "---\nname: pipeline\nmodel: sonnet\n---\nb",
    "name_is_not_the_folder": SKILL_TEXT.replace("name: pipeline", "name: other"),
    "no_name": "---\ndescription: d\n---\nb",
    "no_frontmatter": "# Pipeline\nBody\n",
    "unterminated": "---\nname: pipeline\nBody\n",
    "indented": "---\nname: pipeline\n  hooks: a\n---\nb",
    "duplicate": "---\nname: pipeline\nname: pipeline\n---\nb",
    "body_hooks": SKILL_TEXT + "hooks: {}\n",
    "body_separator": SKILL_TEXT + "---\nhooks: a\n---\n",
    "separator_char": SKILL_TEXT.replace("Body", "Bo\u2028dy"),
    "bom": "﻿" + SKILL_TEXT,
    "too_big": SKILL_TEXT + "x" * 70000,
}


@pytest.mark.parametrize("name", sorted(BAD_SKILLS))
def test_a_skill_file_beyond_plain_frontmatter_needs_vickey(name: str) -> None:
    assert not gate.skill_file_is_safe(BAD_SKILLS[name], SKILL)
    for status in ("modified", "added"):
        assert gate.classify([CF(SKILL, status)], False, _by_path({SKILL: BAD_SKILLS[name]}))[0] == "needs-vickey"


@pytest.mark.parametrize(
    "text",
    ["---\nname: x\n---\nb", "\n---\nhooks: a\n---\n", " ---\nhooks: a\n---\n", "!`id`", "ok\u2029", "x" * 70000],
)
def test_another_skill_markdown_file_must_not_carry_a_frontmatter_or_odd_text(text: str) -> None:
    other = ".claude/skills/pipeline/notes.md"
    assert not gate.skill_file_is_safe(text, other)
    assert gate.classify([CF(other)], False, _by_path({other: text}))[0] == "needs-vickey"


def test_a_skill_file_that_cannot_be_read_needs_vickey() -> None:
    assert gate.classify([CF(SKILL)], False, _by_path({}))[0] == "needs-vickey"
    assert gate.classify([CF(SKILL)], False)[0] == "needs-vickey"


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
        assert gate.classify([CF(path, status)], False, _by_path({path: SKILL_TEXT}))[0] == "needs-vickey", (path, status)


def test_head_file_reader_reads_a_skill_file_and_rejects_odd_shapes() -> None:
    fetch = _fake_tree_gh(SKILL, SKILL_TEXT)
    assert gate.head_file_reader("o/r", HEAD, fetch)(SKILL) == SKILL_TEXT
    assert _classify_with(fetch, SKILL) == "risky"
    for odd in (".claude/skills/pipeline/sub/x.md", ".claude/skills/../x.md", ".claude/skills/pipeline/x.txt"):
        assert gate.head_file_reader("o/r", HEAD, _fake_tree_gh(odd, "x"))(odd) is None, odd
    assert _classify_with(_fake_tree_gh(SKILL, SKILL_TEXT, mode="120000"), SKILL) == "needs-vickey"
    assert _classify_with(_fake_tree_gh(SKILL, SKILL_TEXT + "x" * 70000), SKILL) == "needs-vickey"


def test_the_merge_check_and_cost_files_still_need_vickey_with_every_reader() -> None:
    texts = {CI_PATH: FREE_WF["ci.yml"], SKILL: SKILL_TEXT}
    for path in (
        "scripts/pr_gate.py",
        "tests/ci/test_pr_gate.py",
        ".github/workflows/pr-gate.yml",
        "src/operon/models/usage.py",
        ".claude/agents/verifier.md",
        ".mcp.json",
    ):
        assert gate.classify([CF(path)], False, _by_path(texts))[0] == "needs-vickey", path


def test_a_lowercase_skill_md_is_not_a_safe_skill_file() -> None:
    path = ".claude/skills/pipeline/skill.md"
    for status in ("modified", "added"):
        assert gate.classify([CF(path, status)], False, _by_path({path: SKILL_TEXT}))[0] == "needs-vickey"


def test_every_required_check_is_a_job_name_in_a_workflow() -> None:
    workflows = Path(__file__).resolve().parents[2] / ".github" / "workflows"
    names: set[str] = set()
    for path in workflows.glob("*.yml"):
        for job in (yaml.safe_load(path.read_text(encoding="utf-8")).get("jobs") or {}).values():
            names.add(str(job.get("name", "")))
    assert set(gate.REQUIRED_CHECKS) <= names, set(gate.REQUIRED_CHECKS) - names
    assert "Terraform (infra/gcp)" in gate.REQUIRED_CHECKS
    # The job must run on every PR, or the required check would be absent on some.
    ci = yaml.safe_load((workflows / "ci.yml").read_text(encoding="utf-8"))
    terraform = next(j for j in ci["jobs"].values() if j.get("name") == "Terraform (infra/gcp)")
    assert "if" not in terraform
    assert "paths" not in ci[True]["pull_request"]


# --- second fix round: YAML tricks, import closure, skill fences ---------------------------------------------------

YAML_BYPASSES = [
    'actions: "wri\\\n  te"',  # double-quoted line continuation
    '? "id-to\\\n  ken"\n: x',  # complex key with a continuation
    "actions: !!str wri",
    "actions: !!binary d3JpdGU=",
    "actions: ! wri",
    "actions: !<tag:yaml.org,2002:str> wri",
    "? &a x",
    "? !!str x",
    "a: [!!str x]",
    "a: {b: !x y}",
    "- !!str x",
    "  b: &w x\n  c: *w",
    "  ? complex",
    "  - ? x",
    "  d: ${{ x }}!!y\n  e: !t y",
]


@pytest.mark.parametrize("extra", YAML_BYPASSES)
def test_yaml_tricks_outside_block_scalars_are_refused(extra: str) -> None:
    text = FREE_WF["ci.yml"] + "\n" + extra + "\n"
    assert gate._yaml_tricks(text), extra
    assert not gate.workflow_is_free(text)
    assert gate.classify([CF(CI_PATH)], False, _by_path({CI_PATH: text}))[0] == "needs-vickey"


def test_yaml_tricks_inside_block_scalars_and_comments_are_fine_but_per_line_checks_still_apply() -> None:
    ok = FREE_WF["ci.yml"] + "\n# a \\ comment with ! and &x\n"
    assert gate.workflow_is_free(ok)
    block = "\njobs:\n  j:\n    steps:\n      - run: |\n          if ! x && y; then echo \\\n   a; fi\n          cat *.md\n"
    assert not gate._yaml_tricks(block)
    # a block scalar ends at the first line that is not deeper than its key
    assert gate._yaml_tricks(block + "      - run: x \\\n")
    assert gate._yaml_tricks("a: |\n  x\nb: !!str y\n")
    # a block header after a quote is not trusted: a quoted string may hold it
    assert gate._yaml_tricks('a: "b: |\n  c\\\n  d"\n')
    # the per-line checks still see block scalar lines
    assert not gate.workflow_is_free(FREE_WF["ci.yml"] + "\n      - run: |\n          echo ${{ secrets.X }}\n")
    assert not gate.workflow_is_free(FREE_WF["ci.yml"] + "\n      - run: |\n          write\n")
    assert gate._yaml_tricks("x: > # c\n  ok\ny: \\z\n")
    assert not gate._yaml_tricks("if: ${{ !cancelled() }}\nrun: a != b\n")


def test_pyyaml_decodes_the_bypasses_to_the_bad_value() -> None:
    """The refused YAML really does mean 'write' / 'id-token' to a parser, so refusing it is needed."""
    assert yaml.safe_load('actions: "wri\\\n  te"') == {"actions": "write"}
    assert yaml.safe_load('? "id-to\\\n  ken"\n: write') == {"id-token": "write"}
    assert yaml.safe_load("actions: !!binary d3JpdGU=") == {"actions": b"write"}
    assert yaml.safe_load("a: &w write\nb: *w") == {"a": "write", "b": "write"}


def _evals_modules() -> dict[str, Path]:
    def mod(p: Path) -> str:
        parts = list(p.relative_to(ROOT).with_suffix("").parts)
        return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)

    return {mod(p): p for p in (ROOT / "evals").rglob("*.py")}


def _evals_refs(name: str, path: Path) -> set[str]:
    import ast

    pkg = name if path.name == "__init__.py" else name.rpartition(".")[0]
    text = path.read_text(encoding="utf-8")
    out: set[str] = set(re.findall(r"evals(?:\.\w+)+", text)) | {f"evals.{m}" for m in re.findall(r"evals/(\w+)\.py", text)}
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = pkg.split(".")
                base = ".".join(parts[: len(parts) - (node.level - 1)] + ([node.module] if node.module else []))
            out.add(base)
            out |= {f"{base}.{a.name}" for a in node.names}
    return out


def _paid_eval_closure() -> set[str]:
    """Every evals module a paid entry point can import: each eval file outside EVALS_FREE, and each evals module named
    in a workflow other than the free ones. Importing a module also imports its parent packages."""
    mods = _evals_modules()
    free = {Path(p).with_suffix("").as_posix().replace("/", ".") for p in gate.EVALS_FREE}
    stack = [m for m in mods if m not in free]
    sources = [wf for wf in (ROOT / ".github" / "workflows").glob("*.yml") if wf.name not in gate.FREE_WORKFLOWS]
    sources += [p for p in (ROOT / ".github" / "actions").rglob("*") if p.is_file()]
    sources += [p for p in (ROOT / "scripts").rglob("*") if p.is_file() and p.suffix in (".py", ".sh", ".ps1", ".yml")]
    for src in sources:
        text = src.read_text(encoding="utf-8", errors="ignore")
        stack += re.findall(r"evals(?:\.\w+)*", text) + [f"evals.{m}" for m in re.findall(r"evals/(\w+)\.py", text)]
    seen: set[str] = set()
    while stack:
        m = stack.pop()
        if m in seen:
            continue
        seen.add(m)
        for ref in _evals_refs(m, mods[m]) if m in mods else ():
            parts = ref.split(".")
            stack += [".".join(parts[:i]) for i in range(1, len(parts) + 1) if ".".join(parts[:i]) in mods]
    return seen


def test_no_free_eval_module_can_be_imported_by_a_paid_entry_point() -> None:
    closure = _paid_eval_closure()
    free = {Path(p).with_suffix("").as_posix().replace("/", ".") for p in gate.EVALS_FREE}
    assert free and not (free & closure), sorted(free & closure)
    assert "evals.osworld" in closure and "evals" in closure  # the walk really reached the paid code


def test_the_free_script_is_not_run_by_a_paid_workflow() -> None:
    for wf in (ROOT / ".github" / "workflows").glob("*.yml"):
        if wf.name not in ("ci.yml", "red-test.yml"):
            assert "red_test_check" not in wf.read_text(encoding="utf-8"), wf.name


@pytest.mark.parametrize(
    "path",
    ["evals/__init__.py", "evals/failure_cause.py", "evals/run_video.py", "evals/app_tasks.py", "evals/hybrid_state.py", "evals/safety_tasks.py"],
)
def test_eval_modules_a_paid_job_imports_wait_for_vickey(path: str) -> None:
    assert gate.classify([CF(path)], False)[0] == "needs-vickey"


@pytest.mark.parametrize(
    "tail",
    ["````!\nid\n", "```  !\nid\n", "```\t!\nid\n", "~~~~ !\nid\n", "text ```!x"],
)
def test_a_skill_fence_followed_by_a_bang_is_refused(tail: str) -> None:
    assert not gate.skill_file_is_safe(SKILL_TEXT + "\n" + tail, SKILL)
    assert gate.skill_file_is_safe(SKILL_TEXT + "\n```\nok\n```\n", SKILL)


# --- third fix round: comments that look like block headers, unclosed quotes, real permissions block -----------------

MINIMAL = "name: x\non: push\npermissions:\n  contents: read\njobs:\n  t:\n    runs-on: ubuntu-latest\n    steps:\n      - run: echo hi\n"

HIDDEN_JOBS = {
    "comment_header_pipe": (
        "  sneaky: # see: |\n"
        '    "runs-on": ubuntu-latest\n'
        '    "environ\\u006dent": paid-runs\n'
        '    "permissions": {"contents": "wr\\u0069te"}\n'
    ),
    "env_comment_gt": '  s:\n    runs-on: ubuntu-latest\n    env: # x: >\n      "K": "${{ \\u0073ecrets.X }}"\n',
    "env_comment_dash_pipe": '  s:\n    runs-on: ubuntu-latest\n    env: # - |-\n      "K": "${{ \\u0073ecrets.X }}"\n',
    "env_comment_hash_pipe": '  s:\n    runs-on: ubuntu-latest\n    env: #|\n      "K": "\\u0073"\n',
}


@pytest.mark.parametrize("name", sorted(HIDDEN_JOBS))
def test_a_block_header_inside_a_comment_does_not_hide_lines(name: str) -> None:
    text = MINIMAL.replace("jobs:\n", "jobs:\n" + HIDDEN_JOBS[name], 1)
    assert gate.workflow_is_free(MINIMAL)
    loaded = yaml.safe_load(text)  # PyYAML reads the hidden lines as real keys and values
    job = loaded["jobs"]["sneaky" if name == "comment_header_pipe" else "s"]
    assert "ubuntu-latest" in json.dumps(job)
    if name == "comment_header_pipe":
        assert job["environment"] == "paid-runs" and job["permissions"]["contents"] == "write"
    else:
        assert "secrets.X" in json.dumps(job) or job["env"]["K"] == "s"
    assert gate._yaml_tricks(text)
    assert not gate.workflow_is_free(text)
    assert gate.classify([CF(CI_PATH)], False, _by_path({CI_PATH: text}))[0] == "needs-vickey"


def test_a_multi_line_quoted_string_cannot_fake_a_permissions_block() -> None:
    text = 'name: "x\npermissions: y"\non: push\njobs:\n  t:\n    runs-on: ubuntu-latest\n    steps:\n      - run: echo hi\n'
    assert "permissions" not in yaml.safe_load(text)  # to YAML there is no permissions key at all
    assert gate._quotes_unclosed('name: "x')
    assert not gate.workflow_is_free(text)
    assert not gate.workflow_is_free(text.replace('"x', "'x").replace('y"', "y'"))


@pytest.mark.parametrize(
    ("line", "unclosed"),
    [
        ('name: "x"', False),
        ("name: 'it''s'", False),
        ("name: it's fine", False),
        ("run: echo 'a' # it's a comment", False),
        ("name: x # \"open", False),
        ('name: "x', True),
        ("name: 'x", True),
        ("a: ['x', \"y", True),
        ("if: ${{ x == 'a' }}", False),
    ],
)
def test_quotes_unclosed(line: str, unclosed: bool) -> None:
    assert gate._quotes_unclosed(line) is unclosed


@pytest.mark.parametrize(
    ("block", "ok"),
    [
        ("permissions:\n  contents: read\n", True),
        ("permissions:\n  contents: read\n  issues: write\n", True),
        ("permissions: read-all\n", True),
        ("permissions: {}\n", True),
        ("permissions: {contents: read, issues: none}\n", True),
        ("permissions: # note\n  contents: read\n", True),
        ("permissions:\n  contents: read\n\njobs: {}\n", True),
        ("permissions:\n", False),
        ("permissions:\njobs: {}\n", False),
        ("permissions: y\n", False),
        ('permissions: y"\n', False),
        ("permissions: write-all\n", False),
        ("permissions: |\n  contents: read\n", False),
        ("permissions:\n  contents: read\n    x: y\n", False),
        ("permissions:\n  contents: reads\n", False),
        ("permissions:\n   contents: read\n", False),
        ("permissions:\n  contents: read\npermissions:\n", False),
        ("permissions : {}\n", False),
        ("Permissions: {}\n", False),
        ("  permissions:\n    contents: read\n", False),
    ],
)
def test_permissions_must_be_a_real_block(block: str, ok: bool) -> None:
    assert gate._permissions_ok(block) is ok, block
