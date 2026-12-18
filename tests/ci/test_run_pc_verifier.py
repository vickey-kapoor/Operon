"""The PC verifier runner (KAN-379): the pure pieces and the pass, offline (no network, no claude, no git)."""

from __future__ import annotations

import json
import os
import shutil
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


def test_ci_ready_waits_for_every_required_check() -> None:
    required = ["Lint", "Type check"]
    ci = [run_("Lint"), run_("Type check")]
    assert rv.ci_ready(ci, required)[0] is True
    assert rv.ci_ready([run_("Lint"), run_("Other")], required)[0] is False  # Type check has not started
    assert rv.ci_ready([run_("Lint"), run_("Type check", status="queued", conclusion=None)], required)[0] is False
    assert rv.ci_ready([run_("Lint"), run_("Type check", conclusion="failure")], required)[0] is False
    # An app run named like a required check does not stand in for it.
    assert rv.ci_ready([run_("Lint"), run_("Operon verifier")], ["Lint", "Operon verifier"])[0] is False


def test_required_checks_are_read_from_the_clone_with_ast(tmp_path: Path) -> None:
    gate = tmp_path / "scripts"
    gate.mkdir()
    (gate / "pr_gate.py").write_text(
        'import os\nREQUIRED_CHECKS: tuple[str, ...] = (\n    "Lint",  # a comment\n    "Type check",\n)\nOTHER = os.getcwd()\n',
        encoding="utf-8",
    )
    assert rv.read_required_checks(str(tmp_path)) == ["Lint", "Type check"]
    (gate / "pr_gate.py").write_text('REQUIRED_CHECKS = ["A"]\n', encoding="utf-8")
    assert rv.read_required_checks(str(tmp_path)) == ["A"]
    for bad in ('REQUIRED_CHECKS = tuple(x for x in "ab")\n', "REQUIRED_CHECKS = ()\n", "x = 1\n", "def (:\n", "REQUIRED_CHECKS = (1,)\n"):
        (gate / "pr_gate.py").write_text(bad, encoding="utf-8")
        assert rv.read_required_checks(str(tmp_path)) is None, bad
    (gate / "pr_gate.py").unlink()
    assert rv.read_required_checks(str(tmp_path)) is None


def test_the_real_gate_file_yields_its_required_checks() -> None:
    root = Path(__file__).resolve().parents[2]
    found = rv.read_required_checks(str(root))
    assert found and "Lint" in found and found == list(load_script("pr_gate").REQUIRED_CHECKS)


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
    assert rv.leaks_secret("it has a -----BEGIN " + "EC PRIVATE KEY----- in it", PEM, TOKEN_VALUE)
    assert rv.leaks_secret(f"see {body[:20]} here", PEM, TOKEN_VALUE)
    assert rv.leaks_secret(f"see {body[10:30]} here", PEM, TOKEN_VALUE)  # a slice from the middle
    assert rv.leaks_secret("see " + body[5:25].replace("", " ")[1:-1] + " here", PEM, TOKEN_VALUE)  # split by spaces
    assert rv.leaks_secret(f"the token {TOKEN_VALUE}", PEM, TOKEN_VALUE)
    assert not rv.leaks_secret("A clean review of a.py:3. VERDICT: PASS", PEM, TOKEN_VALUE)
    assert not rv.leaks_secret("A clean review", PEM, "")  # an empty token never matches everything


def test_leak_guard_catches_a_partial_token_and_ignores_the_bare_words() -> None:
    assert rv.leaks_secret(f"half of it: {TOKEN_VALUE[5:30]}", PEM, TOKEN_VALUE)
    assert not rv.leaks_secret("It reads the private key file path only; no PRIVATE KEY text is shown.", PEM, TOKEN_VALUE)
    header = "-----BEGIN " + "RSA PRIVATE KEY-----"
    assert rv.leaks_secret(f"here: {header}", PEM, TOKEN_VALUE)
    assert rv.leaks_secret("-----BEGIN " + "PRIVATE KEY-----", PEM, TOKEN_VALUE)


def test_leak_guard_covers_the_claude_credentials_and_long_base64_runs(tmp_path: Path) -> None:
    creds = tmp_path / ".credentials.json"
    secret = "oauth-" + "Xk9vQ2mT7pL4wZ8nB5cR1dF6"  # a fake long string
    creds.write_text(json.dumps({"claudeAiOauth": {"accessToken": secret, "short": "abc", "n": [secret[::-1]]}}), encoding="utf-8")
    extra = rv.read_credential_strings(creds)
    assert extra is not None and secret in extra and "abc" not in extra
    assert rv.leaks_secret(f"it says {secret[8:30]} here", PEM, TOKEN_VALUE, extra)
    assert rv.leaks_secret(f"reversed {secret[::-1][3:25]}", PEM, TOKEN_VALUE, extra)
    assert not rv.leaks_secret("a clean review", PEM, TOKEN_VALUE, extra)
    assert rv.read_credential_strings(tmp_path / "missing.json") is None
    creds.write_text("not json", encoding="utf-8")
    assert rv.read_credential_strings(creds) is None
    run = "A" * 199
    assert not rv.leaks_secret(run, PEM, TOKEN_VALUE)
    assert rv.leaks_secret(run + "A", PEM, TOKEN_VALUE)
    assert rv.leaks_secret("x " + "Qw1/" * 60, PEM, TOKEN_VALUE)


def test_the_summary_is_capped_at_20000_characters() -> None:
    assert rv.cap_summary("x" * 20000) == "x" * 20000
    cut = rv.cap_summary("x" * 30000)
    assert len(cut) <= 20000 and cut.endswith("cut at 20000 characters.]\n")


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
    raw = config_raw(tmp_path, **over)
    return rv.parse_config({k: v for k, v in raw.items() if v is not None})


def config_raw(tmp_path: Path, **over: Any) -> dict[str, Any]:
    secrets = tmp_path / "home" / ".operon-verifier" / "secrets"
    ssl = tmp_path / "ssl"
    files = {n: tmp_path / n for n in ("claude", "git", "python", "bash")}
    return {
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


def test_post_env_adds_the_app_variables_and_a_fixed_path(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    environ = {"PATH": "/evil/bin:/usr/local/bin", "ANTHROPIC_API_KEY": "sk-x", "GH_TOKEN": "g", "OPERON_OTHER": "1"}
    env = rv.post_env(environ, cfg)
    assert env["OPERON_VERIFIER_APP_ID"] == "5966259"
    assert env["OPERON_VERIFIER_APP_KEY_FILE"] == cfg.key_file
    assert "evil" not in env["PATH"] and "usr/local" not in env["PATH"]  # nothing inherited
    parts = env["PATH"].split(";" if sys.platform == "win32" else ":")
    # Windows puts its system folders first and openssl last; POSIX puts openssl before /usr/bin.
    assert parts[-1 if sys.platform == "win32" else 0] == cfg.openssl_dir
    assert "ANTHROPIC_API_KEY" not in env and "GH_TOKEN" not in env and "OPERON_OTHER" not in env
    assert not any(k.startswith("OPERON") for k in rv.claude_env(environ, cfg))  # claude never gets the app variables


def test_fixed_path_holds_only_system_folders_and_the_given_ones() -> None:
    environ = {"PATH": "C:\\Users\\v\\evil;C:\\Python", "SystemRoot": "C:\\Windows"}
    got = rv.fixed_path(environ, ["C:\\Program Files\\Git\\cmd", "C:\\Users\\x\\.local\\bin"], windows=True)
    assert got.split(";") == [
        "C:\\Windows\\System32", "C:\\Windows", "C:\\Windows\\System32\\WindowsPowerShell\\v1.0",
        "C:\\Program Files\\Git\\cmd", "C:\\Users\\x\\.local\\bin",
    ]  # fmt: skip
    assert "evil" not in got and "Python" not in got
    assert rv.fixed_path({"PATH": "/evil"}, ["/opt/git/cmd", "/home/x/.local/bin"], windows=False) == (
        "/opt/git/cmd:/home/x/.local/bin:/usr/bin:/bin"
    )


def test_the_claude_child_gets_a_fixed_path_and_git_isolation(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    environ = {"PATH": "/evil/bin", "HOME": "/home/v", "SystemRoot": "C:\\Windows", "ANTHROPIC_API_KEY": "sk-x"}
    env = rv.claude_env(environ, cfg)
    entries = env["PATH"].split(os.pathsep if sys.platform == "win32" else ":")
    assert "/evil/bin" not in entries
    assert str(tmp_path) in entries  # the folders of git_exe and claude_exe
    assert env["GIT_CONFIG_NOSYSTEM"] == "1" and env["GIT_TERMINAL_PROMPT"] == "0"
    assert env["GIT_CONFIG_GLOBAL"] == str(Path(cfg.state_dir) / "gitconfig")
    assert Path(env["GIT_CONFIG_GLOBAL"]).read_text() == ""
    assert (env["GIT_CONFIG_KEY_0"], env["GIT_CONFIG_VALUE_0"]) == ("core.hooksPath", os.devnull)
    assert "ANTHROPIC_API_KEY" not in env and env["HOME"] == "/home/v"


def test_rule_path_for_a_home_relative_and_an_absolute_windows_folder() -> None:
    home = "C:\\Users\\operon-verifier"
    inside = "C:\\Users\\operon-verifier\\.operon-verifier\\secrets"
    assert rv.rule_path(inside, home) == "~/.operon-verifier/secrets"
    assert rv.rule_path(inside.lower(), home) == "~/.operon-verifier/secrets"
    assert rv.rule_path("D:\\keys\\Operon", home) == "//d/keys/Operon"
    assert rv.rule_path("C:\\Users\\other\\secrets", home) == "//c/Users/other/secrets"
    assert rv.rule_path("C:\\Users\\operon-verifier\\s", None) == "//c/Users/operon-verifier/s"


def test_access_rules_allow_only_the_clone_and_the_review_and_deny_the_secret_places(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    home = str(tmp_path)
    review = str(tmp_path / "state" / "review" / "7-x")
    allows, denies = rv.access_rules(cfg, review, home, str(tmp_path / "config.json"))
    assert allows == [f"Read({rv.rule_path(cfg.clone_dir, home)}/**)", f"Read({rv.rule_path(review, home)}/**)"]
    assert not any(a.startswith(("Grep(", "Glob(")) for a in allows)  # path rules on those tools never match
    assert f"Read({rv.rule_path(cfg.secrets_dir, home)}/**)" in denies
    assert "Read(~/.claude/**)" in denies and "Read(~/.claude.json)" in denies
    assert f"Read({rv.rule_path(str(Path(cfg.state_dir) / 'logs'), home)}/**)" in denies
    assert f"Read({rv.rule_path(str(tmp_path / 'config.json'), home)})" in denies


def test_claude_argv_is_exactly_the_read_only_form() -> None:
    allows = ["Read(~/clone/**)", "Read(~/review/**)"]
    denies = ["Read(~/.operon-verifier/secrets/**)", "Read(~/.claude/**)"]
    argv = rv.claude_argv("C:\\claude.exe", "opus", allows, denies, "C:\\rev")
    settings = '{"permissions":{"blockReadsOutsideWorkingDirectories":true},"disableAllHooks":true}'
    assert argv == [
        "C:\\claude.exe", "-p", "--model", "opus", "--output-format", "json",
        "--permission-mode", "dontAsk",
        "--settings", settings, "--setting-sources", "user",
        "--allowedTools", *allows,
        "--disallowedTools", "Bash", "PowerShell", "Write", "Edit", "NotebookEdit", "WebFetch", "WebSearch", "Agent",
        "Skill", "SlashCommand", *denies,
        "--add-dir", "C:\\rev", "--strict-mcp-config", "--no-session-persistence", "--max-turns", "60",
    ]  # fmt: skip
    assert json.loads(argv[argv.index("--settings") + 1]) == {
        "permissions": {"blockReadsOutsideWorkingDirectories": True},
        "disableAllHooks": True,
    }
    allowed = argv[argv.index("--allowedTools") + 1 : argv.index("--disallowedTools")]
    assert allowed == allows and not any(a.startswith(("Grep", "Glob", "Bash")) for a in allowed)
    assert argv[argv.index("--permission-mode") + 1] == "dontAsk"


def test_git_runs_with_no_user_config_hooks_or_fsmonitor(tmp_path: Path) -> None:
    env = rv.git_env({"PATH": "x", "GIT_DIR": "evil", "GIT_SSH_COMMAND": "evil", "HOME": "h"}, str(tmp_path / "state"))
    assert env["GIT_CONFIG_NOSYSTEM"] == "1" and env["GIT_TERMINAL_PROMPT"] == "0"
    assert env["GIT_CONFIG_GLOBAL"] == str(tmp_path / "state" / "gitconfig")
    assert Path(env["GIT_CONFIG_GLOBAL"]).read_text() == ""
    assert "GIT_DIR" not in env and "GIT_SSH_COMMAND" not in env
    argv = rv.git_argv("git", ["fetch", "origin", "main"])
    import os

    assert argv == ["git", "-c", f"core.hooksPath={os.devnull}", "-c", "core.fsmonitor=false", "fetch", "origin", "main"]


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
    assert cfg.verifier_model == "opus" and cfg.top_review_model == "opus" and cfg.git_bash is None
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
        self.timeouts: list[float] = []
        self.posts: list[tuple[str, str, str, str]] = []
        self.result: str | None = "Looks fine.\nVERDICT: PASS"
        self.raises: Exception | None = None
        self.seen: Path = tmp_path / "seen-review"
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
        if path == f"/repos/{REPO}/compare/main...{SHA}":
            if accept == "application/vnd.github.diff":
                return self.diff_status, b"diff --git a/f0.py b/f0.py\n"
            # GitHub's real shape: up to 300 files on page 1 (no paging query), none on later pages.
            files = [{"filename": f"f{i}.py", "status": "modified", "additions": 1, "deletions": 0} for i in range(min(self.file_count, 300))]
            return jbody({"files": files})
        raise AssertionError(f"unexpected request {path}")

    def review(self, kind: str, number: int, sha: str, review_dir: Path, timeout_s: float) -> str | None:
        self.reviews.append(kind)
        self.timeouts.append(timeout_s)
        assert sorted(p.name for p in review_dir.iterdir()) == ["ci.json", "diff.patch", "files.json", "pr.json"]
        shutil.rmtree(self.seen, ignore_errors=True)
        shutil.copytree(review_dir, self.seen)  # the real folder is deleted after the PR is handled
        if self.raises is not None:
            raise self.raises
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
    assert not (w.root / f"7-{SHA}").exists()  # deleted once the PR is handled
    review_dir = w.seen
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
    assert "(model opus)" in w.posts[1][3]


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


def test_150_files_are_reviewed_not_skipped(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.file_count = 150
    w.run()
    assert w.reviews == ["verifier"] and [p[2] for p in w.posts] == ["success"]
    assert len(json.loads((w.seen / "files.json").read_text(encoding="utf-8"))) == 150
    assert not any("per_page" in c and "/compare/" in c for c in w.fake.calls)  # the compare is read once, unpaged


def test_a_summary_over_20000_characters_is_cut_before_posting(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.result = ("word " * 6000) + "\nVERDICT: PASS"
    w.run()
    assert len(w.posts[0][3]) <= 20000


def test_the_pass_budget_stops_reviews_that_could_not_finish(tmp_path: Path) -> None:
    w = World(tmp_path, labels=("risky",))
    w.run(budget=rv.Budget(100))  # less than claude_timeout_s (1800)
    assert w.reviews == [] and w.posts == [] and any("budget" in line for line in w.logs)
    clock = [0.0]
    budget = rv.Budget(1800 + 600, clock=lambda: clock[0])

    def tick(kind: str, number: int, sha: str, review_dir: Path, timeout_s: float) -> str | None:
        w.reviews.append(kind)
        w.timeouts.append(timeout_s)
        clock[0] += 1000  # the first review used 1000 s: the top review no longer fits
        return w.result

    rv.run_pass(w.cfg, w.fake.gh, w.root, tick, w.post, lambda s: False, w.logs.append, budget=budget)
    assert w.reviews == ["verifier"] and w.timeouts == [1800.0]
    assert budget.remaining() == 1800 + 600 - 1000


def test_a_head_with_no_verdict_twice_is_not_retried(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.result = "no verdict here"
    attempts_file = tmp_path / "attempts.json"
    for _ in range(4):
        w.run(attempts=rv.Attempts(attempts_file))
    assert w.reviews == ["verifier", "verifier"]
    assert json.loads(attempts_file.read_text(encoding="utf-8")) == {f"7:{SHA}:verifier": 2}
    assert sum("not retrying" in line for line in w.logs) == 2  # once per pass, for the last two passes
    # A PR that is no longer open loses its keys.
    attempts = rv.Attempts(attempts_file)
    attempts.prune({8})
    assert json.loads(attempts_file.read_text(encoding="utf-8")) == {}


def test_a_failed_claude_run_is_not_a_try_but_has_its_own_cap(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.raises = rv.ReviewNotCounted("claude exited 1")
    attempts_file = tmp_path / "attempts.json"
    for _ in range(rv.MAX_UNCOUNTED + 3):
        w.run(attempts=rv.Attempts(attempts_file))
    assert len(w.reviews) == rv.MAX_UNCOUNTED and w.posts == []  # never the normal 2, never forever
    assert json.loads(attempts_file.read_text(encoding="utf-8")) == {f"7:{SHA}:verifier:failed": rv.MAX_UNCOUNTED}
    assert any("not counted as a try" in line for line in w.logs)
    assert any("skipping it until a new commit" in line for line in w.logs)
    skipped = (Path(w.cfg.state_dir) / "skipped.txt").read_text(encoding="utf-8").splitlines()
    assert skipped == [f"PR #7 {SHA[:12]} verifier: claude failed {rv.MAX_UNCOUNTED} times (not counted as tries); skipped until a new commit"]
    attempts_file.write_text("{}", encoding="utf-8")
    w.raises = None
    w.run(attempts=rv.Attempts(attempts_file))
    assert not (Path(w.cfg.state_dir) / "skipped.txt").exists()  # nothing skipped any more: the file goes away


def test_the_review_folder_is_removed_even_when_the_review_fails(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.raises = RuntimeError("boom")
    with pytest.raises(RuntimeError):
        w.run()
    assert not (w.root / f"7-{SHA}").exists()


def test_old_review_folders_are_removed_at_the_start_of_a_pass(tmp_path: Path) -> None:
    w = World(tmp_path)
    old, fresh = w.root / "5-old", w.root / "6-new"
    old.mkdir(parents=True)
    fresh.mkdir()
    (old / "diff.patch").write_text("x")
    two_days_ago = time.time() - 2 * 86400
    os.utime(old, (two_days_ago, two_days_ago))
    w.run(dry_run=True)
    assert not old.exists() and fresh.exists()


@pytest.mark.parametrize("error", [OSError("disk"), subprocess.SubprocessError("x"), ValueError("v"), KeyError("k"), TypeError("t")])
def test_a_bug_shaped_error_on_one_pr_does_not_stop_the_next(tmp_path: Path, error: Exception) -> None:
    w = World(tmp_path)
    w.raises = error
    w.run()
    assert w.posts == [] and any("skipped this pass" in line and type(error).__name__ in line for line in w.logs)


def test_a_nonzero_claude_exit_raises_not_counted_and_a_timeout_does_not(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = make_config(tmp_path)
    logs: list[str] = []
    review = rv.make_review_fn(cfg, str(tmp_path / "config.json"), logs.append)
    run_dir = tmp_path / "rd"
    run_dir.mkdir()
    done = rv.ProcResult(1, b"usage limit reached", b"", False)
    monkeypatch.setattr(rv, "run_process", lambda *a, **k: done)
    with pytest.raises(rv.ReviewNotCounted):
        review("verifier", 7, SHA, run_dir, 10.0)
    assert any("usage limit reached" in line for line in logs)
    done = rv.ProcResult(-9, b"", b"", True)
    assert review("verifier", 7, SHA, run_dir, 10.0) is None  # a timeout is a counted try


def test_required_checks_hold_a_pr_back_until_they_finish(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.run(required=["Check code", "Lint"])  # Lint has not started
    assert w.reviews == [] and any("required check" in line for line in w.logs)
    w.ci = [*GOOD_CI, run_("Lint", app={"id": 15368})]
    w.run(required=["Check code", "Lint"])
    assert w.reviews == ["verifier"]


@pytest.mark.parametrize("error", [KeyError("number"), ValueError("bad"), TypeError("bad")])
def test_main_also_catches_a_bug_shaped_error_from_the_pass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    make_config(tmp_path)
    cfg_file = tmp_path / "cfg.json"
    cfg_file.write_text(json.dumps(config_raw(tmp_path)), encoding="utf-8")

    def boom(*a: Any, **k: Any) -> int:
        raise error

    monkeypatch.setattr(rv, "run", boom)
    assert rv.main(["--config", str(cfg_file)]) == 1
    assert not (tmp_path / "state" / "pass.lock").exists()


def test_main_exits_1_when_the_log_folder_cannot_be_made(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    make_config(tmp_path)
    cfg_file = tmp_path / "cfg.json"
    cfg_file.write_text(json.dumps(config_raw(tmp_path)), encoding="utf-8")

    def no_log(*a: Any, **k: Any) -> Any:
        raise PermissionError(13, "denied")

    monkeypatch.setattr(rv, "RunLog", no_log)
    assert rv.main(["--config", str(cfg_file)]) == 1
    assert capsys.readouterr().err.startswith("error: cannot open the log folder")


def test_main_logs_one_line_and_releases_the_lock_when_the_pass_hits_an_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_config(tmp_path)  # creates the files the config names
    cfg_file = tmp_path / "cfg.json"
    cfg_file.write_text(json.dumps(config_raw(tmp_path)), encoding="utf-8")

    def boom(*a: Any, **k: Any) -> int:
        raise PermissionError("denied")

    monkeypatch.setattr(rv, "run", boom)
    assert rv.main(["--config", str(cfg_file)]) == 1
    state = tmp_path / "state"
    assert not (state / "pass.lock").exists()
    [log] = list((state / "logs").glob("*.log"))
    assert "pass failed: PermissionError" in log.read_text(encoding="utf-8")


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")
def test_a_timeout_kills_a_grandchild_too(tmp_path: Path) -> None:
    pidfile = tmp_path / "pid"
    script = f"sleep 300 & echo $! > {pidfile}; wait"
    done = rv.run_process(["sh", "-c", script], _py_env(), str(tmp_path), 2.0)
    assert done.timed_out is True
    pid = int(pidfile.read_text().strip())
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    raise AssertionError("the grandchild is still running after the timeout")


# --- drift checks on the setup script (it cannot run here; the walk-through on Windows proves it) ---

SETUP_PS1 = Path(__file__).resolve().parents[2] / "scripts" / "setup-pc-verifier.ps1"


def _ps1_function(name: str) -> str:
    text = SETUP_PS1.read_text(encoding="utf-8")
    start = text.index(f"function {name}")
    end = text.find("\nfunction ", start + 1)
    return text[start : end if end != -1 else len(text)]


def test_drift_takeown_always_gives_the_secrets_to_administrators() -> None:
    text = SETUP_PS1.read_text(encoding="utf-8")
    calls = [line for line in text.splitlines() if "takeown.exe" in line and not line.lstrip().startswith("#")]
    assert calls and all("/A" in line.split() for line in calls)


def test_drift_the_secrets_folder_is_locked_in_a_finally() -> None:
    text = SETUP_PS1.read_text(encoding="utf-8")
    finally_at = text.index("} finally {\n        try { $secretsGranted = Lock-SecretsFolder")
    assert text.rfind("try {", 0, finally_at) > text.index("Open-SecretsForAdmin", text.index("function Step-Install"))


def test_drift_the_read_back_never_lists_the_locked_folder() -> None:
    # After its own lock an administrator can neither list the folder nor read its files' attributes.
    assert "Get-ChildItem" not in _ps1_function("Assert-SecretsLocked")
    assert "Get-ChildItem" not in _ps1_function("Assert-AclSafe")
    body = _ps1_function("Lock-SecretsFolder")
    folder_lock = body.index("Set-LockedAcl $SecretsDir")
    assert "Get-ChildItem" not in body[folder_lock:]


def test_drift_the_files_are_read_back_before_the_folder_is_locked() -> None:
    body = _ps1_function("Lock-SecretsFolder")
    folder_lock = body.index("Set-LockedAcl $SecretsDir")
    file_check = body.index("Assert-AclSafe $item.FullName")
    assert body.index("Get-ChildItem") < file_check < folder_lock
    assert body.index("Set-LockedAcl $item.FullName") < file_check  # locked first, then read back
    assert body.index("Assert-AclSafe $SecretsDir") > folder_lock
    # the extra-files check runs while the folder can still be listed
    assert body.index("unexpected item") < folder_lock


def test_the_runners_own_git_gets_the_fixed_path(tmp_path: Path) -> None:
    git_dir = str(tmp_path / "git" / "cmd")
    env = rv.git_env({"PATH": "C:\\evil", "SYSTEMROOT": "C:\\Windows"}, str(tmp_path / "state"), str(Path(git_dir) / "git.exe"))
    assert "evil" not in env["PATH"] and git_dir in env["PATH"].split(os.pathsep)


def test_git_calls_are_bounded_by_the_pass_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = make_config(tmp_path)
    seen: list[float] = []

    def fake_run(argv: Any, env: Any, cwd: Any, timeout: float, *rest: Any) -> Any:
        seen.append(timeout)
        return rv.ProcResult(0, b"", b"", False)

    monkeypatch.setattr(rv, "run_process", fake_run)
    rv._git(cfg, ["fetch"], None)
    rv._git(cfg, ["fetch"], None, budget=rv.Budget(90.0, clock=lambda: 0.0))
    assert seen == [600, 90.0]


def test_drift_the_verifier_path_is_read_unexpanded() -> None:
    body = _ps1_function("Assert-PathSafe")
    assert body.count("DoNotExpandEnvironmentNames") == 2 and "(Get-ItemProperty" not in body


def test_drift_a_failed_file_lock_still_locks_the_folder() -> None:
    body = _ps1_function("Lock-SecretsFolder")
    assert body.index("catch") < body.index("Set-LockedAcl $SecretsDir")
    assert body.count("try { [void](Set-LockedAcl $item.FullName") == 1


@pytest.mark.parametrize("key", ["verifier_model", "top_review_model"])
@pytest.mark.parametrize("model", ["fable", "claude-fable-5-2", "Fable[1m]"])
def test_a_fable_model_is_refused_because_it_may_bill_usage_credits(tmp_path: Path, key: str, model: str) -> None:
    with pytest.raises(rv.ConfigError, match="usage credits"):
        make_config(tmp_path, **{key: model})


def test_skipped_lists_heads_given_up_after_no_verdict_too(tmp_path: Path) -> None:
    attempts = rv.Attempts(tmp_path / "attempts.json")
    for _ in range(rv.MAX_ATTEMPTS):
        attempts.bump(f"7:{SHA}:verifier")
    attempts.bump(f"8:{SHA}:verifier")  # one try left: not skipped
    assert attempts.skipped_lines() == [
        f"PR #7 {SHA[:12]} verifier: {rv.MAX_ATTEMPTS} tries gave no verdict; skipped until a new commit"
    ]
