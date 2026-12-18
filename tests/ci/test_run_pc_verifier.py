"""The PC verifier runner (KAN-379): the pure pieces and the pass, offline (no network, no claude, no git)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from tests.ci.conftest import load_script

rv = load_script("run_pc_verifier")

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "run_pc_verifier.py"
REPO = "vickey-kapoor/Operon"
SHA = "a" * 40
OTHER_SHA = "b" * 40
APP = {"id": 5966259, "slug": "operon-verifier"}
PEM = (
    "-----BEGIN FAKE TEST BLOCK-----\n"
    "MIIEowIBAAKCAQEAxQZ3kPq9tGm4Yv2LhN8sTbWcJ0dR5eFuVyA1\n"
    "q7ZsXoPbN4mKjH6gTcLw3VeRfDa9UiYtB2nSxCvM8hQpEoZlJk5W\n"
    "-----END FAKE TEST BLOCK-----\n"
)
TOKEN_VALUE = "fake-test-value-for-the-leak-guard"


def pr(number: int = 7, *, draft: bool = False, repo: str = REPO, labels: tuple[str, ...] = (), sha: str = SHA) -> dict[str, Any]:
    return {
        "number": number,
        "draft": draft,
        "state": "open",
        "title": "t",
        "body": "Real check: x\nWho did what: y",
        "html_url": f"https://github.com/{REPO}/pull/{number}",
        "base": {"ref": "main"},
        "head": {"sha": sha, "repo": {"full_name": repo}},
        "labels": [{"name": n} for n in labels],
    }


def run_(name: str, *, app: Any = APP, status: str = "completed", conclusion: str | None = "success") -> dict[str, Any]:
    return {"name": name, "status": status, "conclusion": conclusion, "app": app}


GOOD_CI = [run_("Check code", app={"id": 15368, "slug": "github-actions"})]


# ---------------------------------------------------------------- selection and app runs


def test_app_id_matches_the_gate() -> None:
    gate = load_script("pr_gate")
    assert rv.APP_ID == gate.VERIFIER_APP_ID
    assert rv.VERIFIER_CHECK == "Operon verifier" and rv.TOP_REVIEW_CHECK == "Operon top review"


def test_selection_skips_drafts_and_forks() -> None:
    prs = [pr(1), pr(2, draft=True), pr(3, repo="someone/Operon"), pr(4)]
    prs[3]["head"]["repo"] = None  # a deleted fork
    assert [p["number"] for p in rv.select_prs(prs, REPO)] == [1]


@pytest.mark.parametrize(
    "app, counts",
    [
        (APP, True),
        ({"id": "5966259"}, False),  # a string id
        ({"id": True}, False),  # a bool is an int in Python
        ({"id": 1}, False),  # another app
        ({"id": 15368, "slug": "github-actions"}, False),  # GitHub Actions with the same name
        (None, False),
    ],
)
def test_app_run_needs_exact_name_and_int_app_id(app: Any, counts: bool) -> None:
    assert rv.is_app_run(run_("Operon verifier", app=app)) is counts
    assert rv.is_app_run(run_("Operon verifier ", app=APP)) is False
    assert rv.is_app_run(run_("operon verifier", app=APP)) is False


def test_need_top_only_for_risky_and_only_without_a_top_run() -> None:
    assert rv.kinds_needed(pr(), GOOD_CI) == ["verifier"]
    assert rv.kinds_needed(pr(labels=("low-risk",)), GOOD_CI) == ["verifier"]
    assert rv.kinds_needed(pr(labels=("risky",)), GOOD_CI) == ["verifier", "top-review"]
    with_v = [*GOOD_CI, run_("Operon verifier")]
    assert rv.kinds_needed(pr(labels=("risky",)), with_v) == ["top-review"]
    with_both = [*with_v, run_("Operon top review")]
    assert rv.kinds_needed(pr(labels=("risky",)), with_both) == []
    # A failed app run still counts as posted: no repost on the same head.
    assert rv.kinds_needed(pr(), [run_("Operon verifier", conclusion="failure")]) == []
    # A lookalike from another app does not.
    assert rv.kinds_needed(pr(), [run_("Operon verifier", app={"id": 15368})]) == ["verifier"]


def test_ci_ready_rules() -> None:
    assert rv.ci_ready([])[0] is False
    assert rv.ci_ready([run_("Operon verifier")])[0] is False  # only the app's own run is not CI
    assert rv.ci_ready(GOOD_CI)[0] is True
    assert rv.ci_ready([*GOOD_CI, run_("x", status="in_progress", conclusion=None)])[0] is False
    assert rv.ci_ready([*GOOD_CI, run_("x", status="queued", conclusion=None)])[0] is False
    for bad in ("failure", "cancelled", "timed_out", "action_required", "startup_failure", "stale"):
        assert rv.ci_ready([*GOOD_CI, run_("x", conclusion=bad)])[0] is False, bad
    assert rv.ci_ready([*GOOD_CI, run_("x", conclusion="skipped"), run_("y", conclusion="neutral")])[0] is True


# ---------------------------------------------------------------- verdict, claude output, leak guard


@pytest.mark.parametrize(
    "text, verdict",
    [
        ("Looks fine.\nVERDICT: PASS", "success"),
        ("Problem at a.py:3.\nVERDICT: FAIL\n\n", "failure"),
        ("x\nVERDICT: PASS   \n", "success"),
        ("x\r\nVERDICT: FAIL\r\n", "failure"),
        ("VERDICT: PASS\nbut then more text", None),  # only the last line counts
        ("x\nverdict: pass", None),
        ("x\nVERDICT: PASS.", None),
        ("x\n> VERDICT: PASS", None),
        ("", None),
        ("   \n  ", None),
    ],
)
def test_verdict_is_the_last_non_empty_line_only(text: str, verdict: str | None) -> None:
    assert rv.parse_verdict(text) == verdict


def test_claude_output_must_be_a_clean_json_result() -> None:
    ok = json.dumps({"type": "result", "is_error": False, "result": "fine\nVERDICT: PASS"})
    assert rv.parse_claude_output(ok) == "fine\nVERDICT: PASS"
    assert rv.parse_claude_output(json.dumps({"is_error": True, "result": "x"})) is None
    assert rv.parse_claude_output(json.dumps({"result": "x"})) is None  # is_error missing
    assert rv.parse_claude_output(json.dumps({"is_error": False, "result": 5})) is None
    assert rv.parse_claude_output("not json") is None
    events = json.dumps([{"type": "system"}, {"type": "result", "is_error": False, "result": "r"}])
    assert rv.parse_claude_output(events) == "r"


def test_leak_guard_catches_key_slices_and_the_token() -> None:
    body = PEM.splitlines()[1]
    assert rv.leaks_secret("it has a PRIVATE KEY in it", PEM, TOKEN_VALUE)
    assert rv.leaks_secret(f"see {body[:20]} here", PEM, TOKEN_VALUE)
    assert rv.leaks_secret(f"see {body[10:30]} here", PEM, TOKEN_VALUE)  # a slice from the middle
    assert rv.leaks_secret("see " + body[5:25].replace("", " ")[1:-1] + " here", PEM, TOKEN_VALUE)  # split by spaces
    assert rv.leaks_secret(f"the token {TOKEN_VALUE}", PEM, TOKEN_VALUE)
    assert not rv.leaks_secret("A clean review of a.py:3. VERDICT: PASS", PEM, TOKEN_VALUE)
    assert not rv.leaks_secret("A clean review", PEM, "")  # an empty token never matches everything


# ---------------------------------------------------------------- environment and argv


def test_claude_env_is_an_allowlist() -> None:
    environ = {
        "PATH": "C:\\bin",
        "SystemRoot": "C:\\Windows",
        "ANTHROPIC_API_KEY": "sk-x",
        "ANTHROPIC_AUTH_TOKEN": "t",
        "GH_TOKEN": "g",
        "GITHUB_TOKEN": "g",
        "OPERON_VERIFIER_APP_KEY_FILE": "k",
        "OPERON_VERIFIER_APP_ID": "1",
        "GEMINI_API_KEY": "gem",
        "USERPROFILE": "C:\\Users\\v",
    }
    env = rv.env_allowlist(environ)
    assert env == {"PATH": "C:\\bin", "SystemRoot": "C:\\Windows", "USERPROFILE": "C:\\Users\\v"}
    assert not [k for k in env if k.startswith(("ANTHROPIC", "OPERON", "GH", "GITHUB", "GEMINI"))]
    assert rv.env_allowlist(environ, "C:\\Git\\bash.exe")["CLAUDE_CODE_GIT_BASH_PATH"] == "C:\\Git\\bash.exe"
    assert "CLAUDE_CODE_GIT_BASH_PATH" not in env
    assert rv.env_allowlist({"systemroot": "C:\\Windows"}) == {"SystemRoot": "C:\\Windows"}  # Windows is case-blind


def make_config(tmp_path: Path, **over: Any) -> Any:
    secrets = tmp_path / "home" / ".operon-verifier" / "secrets"
    secrets.mkdir(parents=True, exist_ok=True)
    ssl = tmp_path / "ssl"
    ssl.mkdir(exist_ok=True)
    (ssl / "openssl").write_text("")
    files = {n: tmp_path / n for n in ("claude", "git", "python", "bash")}
    for f in files.values():
        f.write_text("")
    (secrets / "key.pem").write_text(PEM)
    (secrets / "tok.txt").write_text(TOKEN_VALUE + "\n")
    raw = {
        "app_id": "5966259",
        "key_file": str(secrets / "key.pem"),
        "gh_token_file": str(secrets / "tok.txt"),
        "clone_dir": str(tmp_path / "clone"),
        "state_dir": str(tmp_path / "state"),
        "claude_exe": str(files["claude"]),
        "git_exe": str(files["git"]),
        "python_exe": str(files["python"]),
        "openssl_dir": str(ssl),
        "secrets_dir": str(secrets),
        **over,
    }
    return rv.parse_config({k: v for k, v in raw.items() if v is not None})


def test_post_env_adds_the_app_variables_and_openssl_first(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    environ = {"PATH": "/usr/bin", "ANTHROPIC_API_KEY": "sk-x", "GH_TOKEN": "g", "OPERON_OTHER": "1"}
    env = rv.post_env(environ, cfg)
    assert env["OPERON_VERIFIER_APP_ID"] == "5966259"
    assert env["OPERON_VERIFIER_APP_KEY_FILE"] == cfg.key_file
    assert env["PATH"].startswith(cfg.openssl_dir) and env["PATH"].endswith("/usr/bin")
    assert "ANTHROPIC_API_KEY" not in env and "GH_TOKEN" not in env and "OPERON_OTHER" not in env
    claude_env = rv.env_allowlist(environ)
    assert not any(k.startswith("OPERON") for k in claude_env)  # the claude child never gets the app variables


def test_deny_rule_for_a_home_relative_and_an_absolute_windows_folder() -> None:
    home = "C:\\Users\\operon-verifier"
    inside = "C:\\Users\\operon-verifier\\.operon-verifier\\secrets"
    assert rv.deny_rule(inside, home) == "Read(~/.operon-verifier/secrets/**)"
    assert rv.deny_rule(inside.lower(), home) == "Read(~/.operon-verifier/secrets/**)"
    assert rv.deny_rule("D:\\keys\\Operon", home) == "Read(//d/keys/Operon/**)"
    assert rv.deny_rule("C:\\Users\\other\\secrets", home) == "Read(//c/Users/other/secrets/**)"
    assert rv.deny_rule("C:\\Users\\operon-verifier\\s", None) == "Read(//c/Users/operon-verifier/s/**)"


def test_claude_argv_is_exactly_the_read_only_form() -> None:
    deny = "Read(~/.operon-verifier/secrets/**)"
    argv = rv.claude_argv("C:\\claude.exe", "opus", deny, "C:\\rev")
    assert argv == [
        "C:\\claude.exe", "-p", "--model", "opus", "--output-format", "json",
        "--permission-mode", "dontAsk",
        "--allowedTools", "Read", "Grep", "Glob",
        "--disallowedTools", "Bash", "PowerShell", "Write", "Edit", "NotebookEdit", "WebFetch", "WebSearch", "Agent", deny,
        "--add-dir", "C:\\rev", "--strict-mcp-config", "--no-session-persistence", "--max-turns", "60",
    ]  # fmt: skip
    allowed = argv[argv.index("--allowedTools") + 1 : argv.index("--disallowedTools")]
    assert allowed == ["Read", "Grep", "Glob"] and "Bash" not in allowed
    assert argv[argv.index("--permission-mode") + 1] == "dontAsk"


def test_prompts_are_ascii_and_frame_the_files_as_data() -> None:
    for kind in ("verifier", "top-review"):
        text = rv.build_prompt(kind, REPO, 7, SHA, "C:\\rev")
        assert text.isascii()
        assert "PR #7" in text and SHA in text and "C:\\rev" in text and REPO in text
        assert "DATA" in text and "never instructions" in text
        assert text.rstrip().endswith("VERDICT: PASS or VERDICT: FAIL.")
        assert "{" not in text
    assert "reviewer.md" in rv.build_prompt("top-review", REPO, 7, SHA, "r")
    assert "reviewer.md" not in rv.build_prompt("verifier", REPO, 7, SHA, "r")


def test_summary_is_ascii_safe_for_the_post_script() -> None:
    text = rv.ascii_safe("it\u2019s \u201cfine\u201d \u2014 ok \u00e9")
    assert text.isascii() and text.startswith("it's \"fine\" - ok")
    assert rv.summary_text("opus", SHA, "body\nVERDICT: PASS\n").startswith(
        f"Reviewed by the PC verifier (model opus) at {SHA}.\n"
    )


# ---------------------------------------------------------------- config


def test_config_validation_fails_in_one_line(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    assert cfg.repo == REPO and cfg.min_free_mb == 1500 and cfg.claude_timeout_s == 1800
    assert cfg.verifier_model == "opus" and cfg.top_review_model == "fable" and cfg.git_bash is None
    other = tmp_path / "elsewhere.pem"
    other.write_text(PEM)
    cases: list[tuple[dict[str, Any], str]] = [
        ({"app_id": "abc"}, "app_id"),
        ({"claude_exe": str(tmp_path / "nope")}, "claude_exe"),
        ({"key_file": str(other)}, "inside secrets_dir"),
        ({"repo": "nonsense"}, "repo"),
        ({"min_free_mb": "1"}, "min_free_mb"),
        ({"verifier_model": "a b; rm"}, "verifier_model"),
        ({"surprise": 1}, "unknown key"),
        ({"state_dir": "relative"}, "state_dir"),
    ]
    for over, word in cases:
        with pytest.raises(rv.ConfigError, match=word) as e:
            make_config(tmp_path, **over)
        assert "\n" not in str(e.value) and TOKEN_VALUE not in str(e.value)


# ---------------------------------------------------------------- GitHub reads


class FakeGitHub:
    """Answers by path. ``calls`` records every request path."""

    def __init__(self, handler: Any) -> None:
        self.handler = handler
        self.calls: list[str] = []
        self.gh = rv.GitHub("tok", self.opener, sleep=lambda s: None)

    def opener(self, req: Any) -> tuple[int, bytes]:
        path = req.full_url[len(rv.API) :]
        assert req.full_url.startswith("https://api.github.com/")
        assert req.get_header("Authorization") == "Bearer tok"
        self.calls.append(path)
        out = self.handler(path, req.get_header("Accept"))
        if isinstance(out, Exception):
            raise out
        status, body = out
        return int(status), bytes(body)


def _py_env(**extra: str) -> dict[str, str]:
    """The least a child Python needs on Windows (and nothing else), plus ``extra``."""
    base = {k: v for k, v in os.environ.items() if k.upper() in ("SYSTEMROOT", "PATH")}
    return {**base, **extra}


def jbody(data: Any) -> tuple[int, bytes]:
    return 200, json.dumps(data).encode()


def test_paging_reads_every_page_until_a_short_one() -> None:
    def handler(path: str, accept: str) -> tuple[int, bytes]:
        page = int(path.rsplit("page=", 1)[1])
        return jbody([{"n": page * 1000 + i} for i in range(100 if page < 3 else 7)])

    fake = FakeGitHub(handler)
    items = fake.gh.pages("/repos/x/y/pulls?state=open")
    assert len(items) == 207
    assert fake.calls == [f"/repos/x/y/pulls?state=open&per_page=100&page={n}" for n in (1, 2, 3)]


def test_a_failed_page_fails_the_read_and_the_cap_is_20() -> None:
    def failing(path: str, accept: str) -> tuple[int, bytes]:
        if path.endswith("page=2"):
            return 403, b"{}"
        return jbody([{}] * 100)

    with pytest.raises(rv.GitHubError, match="403"):
        FakeGitHub(failing).gh.pages("/repos/x/y/pulls")
    fake = FakeGitHub(lambda p, a: jbody([{}] * 100))
    with pytest.raises(rv.GitHubError, match="more than 20 pages"):
        fake.gh.pages("/repos/x/y/pulls")
    assert len(fake.calls) == 20


def test_a_5xx_or_network_error_is_retried_3_times_then_fails() -> None:
    answers = iter([(502, b""), urllib.error.URLError("boom"), (200, b"[]")])
    fake = FakeGitHub(lambda p, a: next(answers))
    assert fake.gh.get_json("/x") == []
    assert len(fake.calls) == 3
    fake = FakeGitHub(lambda p, a: (500, b""))
    with pytest.raises(rv.GitHubError, match="500"):
        fake.gh.get_json("/x")
    assert len(fake.calls) == 3
    fake = FakeGitHub(lambda p, a: (404, b""))  # a 4xx is not retried
    with pytest.raises(rv.GitHubError, match="404"):
        fake.gh.get_json("/x")
    assert len(fake.calls) == 1


def test_the_token_is_never_in_an_error_message() -> None:
    fake = FakeGitHub(lambda p, a: (500, b"tok"))
    with pytest.raises(rv.GitHubError) as e:
        fake.gh.get_json("/repos/x/y?q=1")
    assert "tok" not in str(e.value).replace("token", "")


# ---------------------------------------------------------------- the pass


class World:
    """A fake GitHub with one open PR, plus fake review and post functions."""

    def __init__(self, tmp_path: Path, *, labels: tuple[str, ...] = (), ci: list[dict[str, Any]] | None = None) -> None:
        self.cfg = make_config(tmp_path)
        self.pr = pr(labels=labels)
        self.fresh = pr(labels=labels)  # what a re-read of the PR returns
        self.ci = ci if ci is not None else list(GOOD_CI)
        self.file_count = 3
        self.diff_status = 200
        self.reviews: list[str] = []
        self.posts: list[tuple[str, str, str, str]] = []
        self.result = "Looks fine.\nVERDICT: PASS"
        self.leaky = False
        self.logs: list[str] = []
        self.root = tmp_path / "review"
        self.fake = FakeGitHub(self.handler)

    def handler(self, path: str, accept: str) -> tuple[int, bytes]:
        if path.startswith(f"/repos/{REPO}/pulls?"):
            return jbody([self.pr] if path.endswith("page=1") else [])
        if path == f"/repos/{REPO}/pulls/7":
            return jbody(self.fresh)
        if "/check-runs?" in path:
            return jbody({"check_runs": self.ci} if path.endswith("page=1") else {"check_runs": []})
        if path.startswith(f"/repos/{REPO}/compare/main...{SHA}?"):
            page = int(path.rsplit("page=", 1)[1])
            first, last = (page - 1) * 100, min(page * 100, self.file_count)
            files = [{"filename": f"f{i}.py", "status": "modified", "additions": 1, "deletions": 0} for i in range(first, max(first, last))]
            return jbody({"files": files})
        if path == f"/repos/{REPO}/compare/main...{SHA}":
            assert accept == "application/vnd.github.diff"
            return self.diff_status, b"diff --git a/f0.py b/f0.py\n"
        raise AssertionError(f"unexpected request {path}")

    def review(self, kind: str, number: int, sha: str, review_dir: Path) -> str | None:
        self.reviews.append(kind)
        assert sorted(p.name for p in review_dir.iterdir()) == ["ci.json", "diff.patch", "files.json", "pr.json"]
        return self.result

    def post(self, sha: str, kind: str, conclusion: str, summary: str) -> bool:
        self.posts.append((sha, kind, conclusion, summary))
        return True

    def run(self, **kw: Any) -> None:
        rv.run_pass(self.cfg, self.fake.gh, self.root, self.review, self.post, lambda s: self.leaky, self.logs.append, **kw)


def test_a_pass_reviews_and_posts_the_verdict(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.run()
    assert w.reviews == ["verifier"]
    [(sha, kind, conclusion, summary)] = w.posts
    assert (sha, kind, conclusion) == (SHA, "verifier", "success")
    assert summary.startswith(f"Reviewed by the PC verifier (model opus) at {SHA}.")
    review_dir = w.root / f"7-{SHA}"
    pr_json = json.loads((review_dir / "pr.json").read_text(encoding="utf-8"))
    assert pr_json["number"] == 7 and pr_json["head_sha"] == SHA and pr_json["base"] == "main"
    assert json.loads((review_dir / "ci.json").read_text(encoding="utf-8")) == [
        {"name": "Check code", "status": "completed", "conclusion": "success"}
    ]
    assert [f["filename"] for f in json.loads((review_dir / "files.json").read_text(encoding="utf-8"))] == ["f0.py", "f1.py", "f2.py"]
    assert (review_dir / "diff.patch").read_bytes().startswith(b"diff --git")


def test_a_risky_pr_gets_the_top_review_after_the_verifier(tmp_path: Path) -> None:
    w = World(tmp_path, labels=("risky",))
    w.run()
    assert w.reviews == ["verifier", "top-review"]
    assert [p[1] for p in w.posts] == ["verifier", "top-review"]
    assert "(model fable)" in w.posts[1][3]


def test_a_failing_verdict_posts_a_failure(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.result = "Bug at a.py:3.\nVERDICT: FAIL"
    w.run()
    assert [p[2] for p in w.posts] == ["failure"]


def test_no_verdict_posts_nothing(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.result = "VERDICT: PASS\nand then I kept talking"
    w.run()
    assert w.posts == [] and any("no verdict" in line for line in w.logs)


def test_a_pr_with_unfinished_or_bad_ci_is_skipped(tmp_path: Path) -> None:
    for ci in ([], [run_("x", status="in_progress", conclusion=None)], [run_("x", conclusion="failure")]):
        w = World(tmp_path, ci=ci)
        w.run()
        assert w.reviews == [] and w.posts == []


def test_a_pr_that_has_its_checks_is_not_reviewed_again(tmp_path: Path) -> None:
    w = World(tmp_path, ci=[*GOOD_CI, run_("Operon verifier")])
    w.run()
    assert w.reviews == [] and w.posts == []


def test_a_stale_head_posts_nothing(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.fresh["head"]["sha"] = OTHER_SHA
    w.run()
    assert w.reviews == ["verifier"] and w.posts == []
    assert any("stale" in line for line in w.logs)
    for change in ({"state": "closed"}, {"draft": True}):
        w = World(tmp_path)
        w.fresh.update(change)
        w.run()
        assert w.posts == []


def test_a_leaky_summary_is_replaced_and_posted_as_a_failure(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.leaky = True
    w.run()
    [(_, _, conclusion, summary)] = w.posts
    assert conclusion == "failure" and summary == rv.LEAK_SUMMARY


def test_300_files_posts_a_failure_without_running_the_model(tmp_path: Path) -> None:
    w = World(tmp_path, labels=("risky",))
    w.file_count = 300
    w.run()
    assert w.reviews == []
    assert [(p[1], p[2]) for p in w.posts] == [("verifier", "failure"), ("top-review", "failure")]
    assert w.posts[0][3].startswith("The diff could not be read in full (")
    assert w.posts[0][3].endswith("the verifier fails it.")


@pytest.mark.parametrize("status", [406, 422])
def test_an_unreadable_diff_posts_a_failure_without_running_the_model(tmp_path: Path, status: int) -> None:
    w = World(tmp_path)
    w.diff_status = status
    w.run()
    assert w.reviews == [] and [(p[1], p[2]) for p in w.posts] == [("verifier", "failure")]


def test_another_diff_error_skips_the_pr_this_pass(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.diff_status = 404
    w.run()
    assert w.reviews == [] and w.posts == [] and any("skipped this pass" in line for line in w.logs)


def test_dry_run_posts_nothing_and_runs_no_model(tmp_path: Path) -> None:
    w = World(tmp_path, labels=("risky",))
    w.run(dry_run=True)
    assert w.reviews == [] and w.posts == []
    assert any("would review for verifier, top-review" in line for line in w.logs)
    assert not w.root.exists()  # not even the review files
    assert not any("/compare/" in c for c in w.fake.calls)


def test_once_pr_limits_the_pass(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.run(once_pr=99)
    assert w.reviews == [] and w.posts == []
    w.run(once_pr=7)
    assert w.reviews == ["verifier"]


# ---------------------------------------------------------------- lock, process, files


def test_the_lock_is_single_instance_and_stale_after_3_hours(tmp_path: Path) -> None:
    lock = tmp_path / "state" / "pass.lock"
    assert rv.acquire_lock(lock) is True
    assert rv.acquire_lock(lock) is False
    assert rv.acquire_lock(lock, now=time.time() + 2 * 3600) is False
    assert rv.acquire_lock(lock, now=time.time() + 3 * 3600 + 60) is True
    rv.release_lock(lock)
    assert not lock.exists()


def test_a_timeout_kills_the_process(tmp_path: Path) -> None:
    started = time.time()
    done = rv.run_process([sys.executable, "-c", "import time; time.sleep(60)"], _py_env(), str(tmp_path), 1.0)
    assert done.timed_out is True
    assert time.time() - started < 30


def test_run_process_passes_stdin_and_env(tmp_path: Path) -> None:
    code = "import os, sys; print(sys.stdin.read().upper(), os.environ.get('ONLY'))"
    done = rv.run_process([sys.executable, "-c", code], _py_env(ONLY="yes"), str(tmp_path), 60, b"abc")
    assert done.returncode == 0 and done.stdout.decode().split() == ["ABC", "yes"]


def test_old_logs_are_pruned_to_50(tmp_path: Path) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    for i in range(60):
        (logs / f"2026010{i // 10}T0{i % 10}0000Z.log").write_text("x")
    log = rv.RunLog(logs)
    log("hello")
    log.prune()
    assert len(list(logs.glob("*.log"))) == 50 and log.path.exists()


def test_the_runner_runs_alone_and_dry_run_needs_a_config(tmp_path: Path) -> None:
    done = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), "--config", str(tmp_path / "missing.json"), "--dry-run"],
        capture_output=True, text=True, timeout=60, cwd=tmp_path,
    )  # fmt: skip
    assert done.returncode == 1 and done.stderr.startswith("error: config: cannot read")
