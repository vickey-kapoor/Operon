"""WebGames runner (KAN-483), offline: a tiny fake page and task file, a fake ``operon run``; no network, no node."""

from __future__ import annotations

import hashlib
import http.client
import json
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from evals import bench_runner
from evals import webgames as w
from tests.evals.fake_operon_process import fake_operon_python, gone
from tests.evals.test_bench_runner import full_disk_report, printed_report
from tests.fixtures.fresh_look import COUNTS, write_fresh_look

WORD_A = "alpha-Word-123"
WORD_B = "bravo-Word-456"
WORD_DROPPED = "charlie-Word-789"
RUN_ID = "0a1b2c3d4e5f"


def _row(path: str, word: str, variant: str | None = "base", difficulty: str | None = "easy") -> dict:
    row = {"path": path, "title": path.title(), "description": f"Solve {path}", "icon": "x", "tags": ["click", "more"],
           "password": word, "difficulty": difficulty, "id": path}
    if variant:
        row["variant"] = variant
    return row


ROWS = [_row("one", WORD_A), _row("one-easy", "delta-Word-000", "easy"), _row("maze/*", WORD_B, None, None),
        _row("robo-check", WORD_DROPPED, None, None)]


def fake_operon(answers: list[str | None], *, status: str = "succeeded", seen: list | None = None,
                cost: float = 0.0, exit_code: int = 0, detail: str | None = None, cause: str | None = None):
    """A stand-in for ``operon run``: saves one step per answer (None is a click), then the run's state."""

    def run(cmd, **kwargs):
        if seen is not None:
            seen.append((cmd, kwargs))
        run_dir = Path(kwargs["env"]["OPERON_RUNS_ROOT"]) / RUN_ID
        rows = []
        for i, answer in enumerate(answers, 1):
            action = {"action_type": "click", "x": 1, "y": 1} if answer is None else {"action_type": "stop", "text": answer}
            rows.append({"step_index": i, "executed_action": {"action": action, "success": True}})
        (run_dir / "step_1").mkdir(parents=True, exist_ok=True)
        (run_dir / "step_1" / "policy_usage.json").write_text(json.dumps({"estimated_cost_usd": cost}), encoding="utf-8")
        write_fresh_look(run_dir)
        (run_dir / "run.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        (run_dir / "state.json").write_text(json.dumps({"status": status, "failure_detail": detail, "failure_cause": cause}), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, exit_code, f"Run {RUN_ID} started\n", "")

    return run


def _run_cli(site_dir: Path, tasks_file: Path, out: Path, run, *extra: str, code: int = 0) -> dict:
    assert w.main(["run", "--site", str(site_dir), "--tasks-file", str(tasks_file), "--out-dir", str(out), *extra],
                  run=run) == code
    return json.loads(next(out.glob("webgames-*/webgames-*.json")).read_text(encoding="utf-8"))


def _score(site_dir: Path, tasks_file: Path, tmp_path: Path, run, *, code: int = 0) -> dict:
    return _run_cli(site_dir, tasks_file, tmp_path / "out", run, "--only", "one", code=code)["results"][0]


# -- the list --------------------------------------------------------------------------------------


def test_freeze_takes_one_base_puzzle_per_family_and_no_password() -> None:
    tasks = w.freeze_tasks(ROWS)
    assert [t["task_id"] for t in tasks] == ["one", "maze"]
    assert tasks[1] == {"task_id": "maze", "path": "maze", "title": "Maze/*", "description": "Solve maze/*",
                        "skill": "click", "tags": ["click", "more"], "difficulty": None}
    assert WORD_A not in json.dumps(w.frozen_document(ROWS))


def test_freeze_refuses_another_file(tmp_path: Path) -> None:
    other = tmp_path / "other.jsonl"
    other.write_text(json.dumps(ROWS[0]), encoding="utf-8")
    with pytest.raises(SystemExit):
        w.main(["freeze", "--source", str(other), "--out", str(tmp_path / "x.json")])
    assert not (tmp_path / "x.json").exists()


def test_the_committed_list() -> None:
    document = json.loads(w.TASKS_FILE.read_text(encoding="utf-8"))
    assert set(document) == {"source", "commit", "tasks_sha256", "license", "attribution", "selection", "tasks"}
    assert (document["source"], document["commit"]) == (w.SOURCE_REPO, w.SOURCE_COMMIT)
    assert document["tasks_sha256"] == w.TASKS_SHA256 and document["license"] == "Apache-2.0"
    tasks = document["tasks"]
    assert len(tasks) == w.SUITE_SIZE == len({t["task_id"] for t in tasks}) == 52
    assert [t["task_id"] for t in tasks[:5]] == ["date", "buttons", "click-cubed", "patience", "slider-symphony"]
    assert "robo-check" not in {t["task_id"] for t in tasks}
    fields = {"task_id", "path", "title", "description", "skill", "tags", "difficulty"}
    assert all(set(t) == fields and w.TASK_ID_RE.fullmatch(t["task_id"]) for t in tasks)


def test_52_tasks_fit_one_job() -> None:
    assert w.SUITE_SIZE * w.TASK_TIMEOUT_S <= 355 * 60


def test_only_takes_an_exact_id_over_a_prefix() -> None:
    tasks = [{"task_id": "date"}, {"task_id": "date-x"}]
    assert w.select_tasks(tasks, "date", 0) == [tasks[0]]
    assert w.select_tasks(tasks, "dat", 0) == tasks
    assert w.select_tasks(tasks, "", 1) == tasks[:1]


def test_list_needs_no_site(tasks_file: Path, capsys) -> None:
    assert w.main(["run", "--list", "--tasks-file", str(tasks_file)]) == 0
    assert "maze" in capsys.readouterr().out


# -- one task ----------------------------------------------------------------------------------------


def test_the_settings_are_set_not_inherited(monkeypatch) -> None:
    for name in ("OPERON_TRUST_ALLOW_DOMAINS", "OPERON_TRUST_GATE", "OPERON_BENCHMARK",
                 "OPERON_DONE_CHECK", "OPERON_TOOLS", "OPERON_BROWSER_PROFILE", "GEMINI_API_BASE_URL"):
        monkeypatch.setenv(name, "something-else")
    env = w.operon_env("/r")
    assert env["OPERON_TRUST_ALLOW_DOMAINS"] == "127.0.0.1" and env["OPERON_TRUST_GATE"] == "on"
    assert env["OPERON_BENCHMARK"] == "on" and env["OPERON_TOOLS"] == "off"
    assert env["OPERON_DONE_CHECK"] == "off" and env["OPERON_BROWSER_PROFILE"] == "off"
    assert env["GEMINI_API_BASE_URL"].startswith("https://generativelanguage.googleapis.com/")


def test_the_command_and_environment_never_hold_a_password(site_dir: Path, tasks_file: Path, tmp_path: Path) -> None:
    seen: list = []
    row = _score(site_dir, tasks_file, tmp_path, fake_operon(["x"], seen=seen))
    cmd, kwargs = seen[0]
    assert cmd[1:5] == ["-m", "operon.cli", "run", "--url"] and cmd[5].endswith("/one")
    assert cmd[5].startswith("http://127.0.0.1:") and cmd[-1] == w.prompt_for({"description": "Solve one"}, cmd[5])
    assert kwargs["stdin"] == subprocess.DEVNULL and kwargs["timeout"] == w.TASK_TIMEOUT_S
    given = json.dumps([cmd, kwargs["env"]]).lower()
    assert WORD_A.lower() not in given and row["page_solved"] is False


@pytest.mark.parametrize(("answers", "status", "passed", "answered"), [
    ([None, f"The password is {WORD_A}."], "succeeded", True, True),
    ([f"The password is {WORD_B}."], "succeeded", False, True),
    (["I am done."], "succeeded", False, True),
    ([f"It is {WORD_A}.", "I am done."], "succeeded", False, True),  # only the last step counts
    ([f"It is {WORD_A}.", None], "succeeded", False, False),
    ([WORD_A.upper()], "succeeded", False, True),
    ([WORD_A], "failed", False, True),
])
def test_a_task_passes_only_on_the_right_password_in_the_final_answer(
        site_dir: Path, tasks_file: Path, tmp_path: Path, answers, status, passed, answered) -> None:
    row = _score(site_dir, tasks_file, tmp_path, fake_operon(answers, status=status))
    assert (row["passed"], row["answered"], row["status"]) == (passed, answered, "passed" if passed else "failed"), row
    assert row["error"] is None if passed else row["error"]
    assert row["steps"] == len(answers)


def test_the_error_of_a_failed_task_says_what_was_missing(site_dir: Path, tasks_file: Path, tmp_path: Path) -> None:
    run = fake_operon(["nope"], detail=f"the model said {WORD_B.upper()}")
    row = _score(site_dir, tasks_file, tmp_path, run)
    assert row["error"] == "the final answer did not hold the right password; the model said [password]"
    assert row["failure_cause"] == "wrong_result"


def test_a_password_across_the_cut_leaves_no_fragment(site_dir: Path, tasks_file: Path, tmp_path: Path) -> None:
    run = fake_operon([None], status="failed", detail="y" * 275 + WORD_A)
    row = _score(site_dir, tasks_file, tmp_path, run)
    assert row["error"].startswith("no final answer; ") and len(row["error"]) <= 300
    assert "alpha" not in row["error"]


@pytest.mark.parametrize(("status", "cause", "expected"), [
    ("running", None, ("timed_out", False, False, "timeout")),
    ("succeeded", None, ("passed", True, True, None)),  # it had ended in time, then hung while shutting down
    ("failed", "max_steps", ("failed", False, True, "max_steps")),
])
def test_a_timeout_fails_unless_the_run_had_already_ended(site_dir: Path, tasks_file: Path, tmp_path: Path, status,
                                                          cause, expected) -> None:
    saved = fake_operon([WORD_A], status=status, cause=cause)

    def run(cmd, **kwargs):
        saved(cmd, **kwargs)
        raise subprocess.TimeoutExpired(cmd, 1, output=f"Run {RUN_ID} started\n{WORD_A}".encode())

    row = _score(site_dir, tasks_file, tmp_path, run)
    assert (row["status"], row["passed"], row["answered"], row["failure_cause"]) == expected
    log = next((tmp_path / "out").glob("webgames-*/logs/one.log")).read_text(encoding="utf-8")
    assert "[password]" in log and WORD_A not in log


@pytest.mark.parametrize("crash", ["raises", "exit"])
def test_a_crash_is_an_error_row_with_masked_words(site_dir: Path, tasks_file: Path, tmp_path: Path, crash) -> None:
    def run(cmd, **kwargs):
        if crash == "raises":
            raise RuntimeError(f"boom {WORD_A}")
        return subprocess.CompletedProcess(cmd, 3, "", f"Traceback\nboom {WORD_A}\n")

    row = _score(site_dir, tasks_file, tmp_path, run, code=1)  # the one task broke down: no score
    assert (row["status"], row["failure_cause"], row["passed"]) == ("error", "bench_error", False)
    assert "boom [password]" in row["error"]


@pytest.mark.parametrize(("status", "exit_code", "timed_out", "why"), [
    ("running", 1, False, "operon run exited 1 before the run ended"),
    ("pending", 0, True, "operon run did not start a run before the time limit"),
])
def test_kan_515_a_run_that_broke_off_is_an_error(site_dir: Path, tasks_file: Path, tmp_path: Path, status, exit_code,
                                                  timed_out, why) -> None:
    saved = fake_operon([None], status=status, exit_code=exit_code)

    def run(cmd, **kwargs):
        done = saved(cmd, **kwargs)
        if timed_out:
            raise subprocess.TimeoutExpired(cmd, 1, output=done.stdout.encode())
        return done

    row = _score(site_dir, tasks_file, tmp_path, run, code=1)
    assert row["status"] == "error" and row["error"].startswith(why)


@pytest.mark.parametrize(("cause", "detail", "settled", "code"), [
    ("api_error", "401 bad key", "api_error", 1),
    ("perception_failed", "TargetClosedError: the browser died", "run_crashed", 1),
    ("perception_failed", "ValueError: the reply was not JSON", "perception_failed", 0),  # the model's own failure
    ("api_error", "candidate content was missing", "perception_failed", 0),  # so is an empty reply
    ("max_steps", None, "max_steps", 0),
])
def test_kan_515_a_run_in_which_every_task_broke_down_exits_1_and_keeps_its_report(
        site_dir: Path, tasks_file: Path, tmp_path: Path, capsys, cause, detail, settled, code) -> None:
    run = fake_operon([None], status="failed", cause=cause, detail=detail, cost=0.25)
    report = _run_cli(site_dir, tasks_file, tmp_path / "out", run, code=code)
    assert [r["failure_cause"] for r in report["results"]] == [settled] * 2
    assert report["complete"] is True and report["summary"]["cost_usd"] == 0.5
    assert ("::error::Every task broke down" in capsys.readouterr().out) == bool(code)


# -- the loop ----------------------------------------------------------------------------------------


def test_the_report_holds_no_password_and_sums_by_skill(site_dir: Path, tasks_file: Path, tmp_path: Path,
                                                        capsys) -> None:
    report = _run_cli(site_dir, tasks_file, tmp_path / "out", fake_operon([f"{WORD_A} {WORD_B}"], cost=0.25,
                                                                         detail=WORD_DROPPED))
    keys = {"benchmark", "harness", "auto_confirm", "started_at", "source_commit", "git_sha", "version", "model",
            "model_id", "run_uid", "label", "max_steps", "cost_cap_usd", "tasks_planned", "suite_size",
            "gemini_base_url", "complete", "budget_stop", "summary", "results", "prices", "finished_at", "fresh_look"}
    assert set(report) == keys and report["benchmark"] == "webgames-base" and report["suite_size"] == 52
    assert report["complete"] is True and report["budget_stop"] is False and report["cost_cap_usd"] == 2.0
    assert report["label"].endswith("· WebGames") and report["max_steps"] == 30
    summary = report["summary"]
    assert (summary["tasks"], summary["passed"], summary["cost_usd"]) == (2, 2, 0.5)
    assert summary["by_skill"] == {"click": {"tasks": 2, "passed": 2}}
    assert report["fresh_look"] == "watch" and report["results"][0]["fresh_look"] == COUNTS
    assert [r["page_solved"] for r in report["results"]] == [False, None]  # the maze page never reports
    text = (json.dumps(report) + capsys.readouterr().out).lower()
    assert not any(word.lower() in text for word in (WORD_A, WORD_B, WORD_DROPPED))


def test_the_cost_cap_stops_between_tasks(site_dir: Path, tasks_file: Path, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MAX_RUN_COST_USD", "0.1")
    report = _run_cli(site_dir, tasks_file, tmp_path / "out", fake_operon(["x"], cost=0.25))
    assert report["budget_stop"] is True and report["cost_cap_usd"] == 0.1
    assert len(report["results"]) == 1 and report["tasks_planned"] == 2


def test_a_cap_of_zero_is_no_cap(site_dir: Path, tasks_file: Path, tmp_path: Path) -> None:
    report = _run_cli(site_dir, tasks_file, tmp_path / "out", fake_operon(["x"], cost=9.0), "--max-cost-usd", "0")
    assert len(report["results"]) == 2


@pytest.mark.parametrize("damage", ["no page", "changed tasks", "empty word"])
def test_a_bad_site_is_refused_before_any_task(site_dir: Path, tasks_file: Path, tmp_path: Path, monkeypatch,
                                               damage) -> None:
    if damage == "no page":
        (site_dir / "dist" / "index.html").unlink()
    else:
        rows = [{**r, "password": ""} for r in ROWS]
        body = "\n".join(json.dumps(r) for r in rows).encode()
        (site_dir / w.TASKS_NAME).write_bytes(body)
        if damage == "empty word":
            monkeypatch.setattr(w, "TASKS_SHA256", hashlib.sha256(body).hexdigest())
    seen: list = []
    with pytest.raises(SystemExit):
        w.main(["run", "--site", str(site_dir), "--tasks-file", str(tasks_file), "--out-dir", str(tmp_path / "out")],
               run=fake_operon(["x"], seen=seen))
    assert not seen and not (tmp_path / "out").exists()


# -- the server --------------------------------------------------------------------------------------


def _ask(server: w.PuzzleServer, path: str, dest: str | None = None, *, method: str = "GET", body: str = "",
         host: str | None = None):
    conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
    headers = {"Host": host or f"127.0.0.1:{server.port}"}
    if dest:
        headers["Sec-Fetch-Dest"] = dest
    conn.request(method, path, body=body or None, headers=headers)
    response = conn.getresponse()
    data = response.read()
    conn.close()
    return response.status, dict(response.getheaders()), data


def test_the_server_serves_the_page_and_hides_the_script_as_a_page(site_dir: Path) -> None:
    with w.PuzzleServer(w.load_files(site_dir / "dist")) as server:
        for path in ("/", "/one", "/maze/deep"):
            status, headers, data = _ask(server, path, "document")
            assert (status, data) == (200, b"<html>page</html>") and headers["Content-Type"].startswith("text/html")
        status, headers, _ = _ask(server, "/assets/app.js", "script")
        assert status == 200 and headers["Content-Type"].startswith("text/javascript")
        assert headers["Cache-Control"] == "no-store"
        assert _ask(server, "/code.wasm", "empty")[1]["Content-Type"] == "application/wasm"
        for dest in ("document", "iframe", "frame", "embed", "object", None):
            assert _ask(server, "/assets/app.js", dest)[0] == 404, dest
        assert _ask(server, "/assets/%61pp.js", "document")[0] == 404
        assert _ask(server, "/assets/none.js", "script")[0] == 404
        for path in ("/../" + w.TASKS_NAME, "/%2e%2e/" + w.TASKS_NAME, "/assets/..%2f..%2f" + w.TASKS_NAME,
                     "//etc/hosts.conf", "/" + w.TASKS_NAME):
            assert _ask(server, path, "empty")[0] == 404, path
        assert _ask(server, "/", "document", host=f"localhost:{server.port}")[0] == 404


@pytest.mark.parametrize("path", [
    "/?showDownloads=true",
    "/one?x=1&SHOWDIFFICULTIES=true",
    "/?show%44ownloads=true",
    "//evil.example/?showDownloads=true",
    "/%5Cevil.example?showDownloads=true",
    "/%0d%0aX-Injected:%201?showDownloads=true",
])
def test_the_download_switches_are_redirected_away(site_dir: Path, path: str) -> None:
    with w.PuzzleServer(w.load_files(site_dir / "dist")) as server:
        status, headers, _ = _ask(server, path, "document")
        assert (status, headers["Location"]) == (302, "?")  # nothing of the request is echoed
        assert "X-Injected" not in headers
        # A browser resolves "?" to the same address with an empty query (RFC 3986 5.3). Built by hand, because
        # urljoin before Python 3.14 keeps the old query.
        after = urlsplit(server.url + path)._replace(query="")
        assert after.hostname == "127.0.0.1"
        assert not any(name in after.geturl().lower() for name in w.HIDDEN_QUERIES)
        for target in (after.path, after.path + "?"):  # an empty query is not redirected again
            status, headers, _ = _ask(server, target, "document")
            assert status != 302 and "Location" not in headers, target


def test_the_server_records_completions(site_dir: Path) -> None:
    with w.PuzzleServer(w.load_files(site_dir / "dist")) as server:
        for path, body in (("/api/record-view", '{"taskId": "seen"}'), ("/api/record-completion", '{"taskId": "one"}'),
                           ("/api/record-completion", "not json"), ("/api/record-completion", "[1]")):
            status, _, data = _ask(server, path, method="POST", body=body)
            assert (status, json.loads(data)) == (200, {"success": True})
        # Headers only: a body the server rejects unread makes its close a reset (WinError 10053, KAN-617).
        conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
        conn.putrequest("POST", "/api/record-completion", skip_host=True)
        conn.putheader("Host", f"127.0.0.1:{server.port}")
        conn.putheader("Content-Length", "20000")
        conn.endheaders()
        assert conn.getresponse().status == 413
        conn.close()
        assert _ask(server, "/api/other", method="POST", body="{}")[0] == 404
        assert server.completed == {"one"}


def test_page_solved_comes_from_the_page_and_is_not_the_score(site_dir: Path, tasks_file: Path, tmp_path: Path) -> None:
    saved = fake_operon(["nothing"])

    def run(cmd, **kwargs):
        port = int(cmd[5].split(":")[2].split("/")[0])
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("POST", "/api/record-completion", body='{"taskId": "one"}')
        conn.getresponse().read()
        conn.close()
        return saved(cmd, **kwargs)

    row = _score(site_dir, tasks_file, tmp_path, run)
    assert row["page_solved"] is True and row["passed"] is False


# -- fetch -------------------------------------------------------------------------------------------


def fake_tools(rows_body: bytes, calls: list, head: str = w.SOURCE_COMMIT):
    def run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        cwd = Path(kwargs["cwd"])
        if "checkout" in cmd:
            (cwd / "webgames").mkdir()
            (cwd / "LICENSE").write_text("Apache", encoding="utf-8")
            (cwd / w.TASKS_PATH).parent.mkdir(parents=True)
            (cwd / w.TASKS_PATH).write_bytes(rows_body)
        if "vite" in cmd:
            (cwd / "dist").mkdir()
            (cwd / "dist" / "index.html").write_text("new page", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, head + "\n" if "rev-parse" in cmd else "", "")

    return run


def test_fetch_builds_the_folder_and_passes_no_key_to_npm(site_dir: Path, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(w.shutil, "which", lambda name: name)
    for name in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GH_PAT", "OPERON_SECRETS"):
        monkeypatch.setenv(name, "fake-test-key")
    for name in ("HTTPS_PROXY", "NODE_EXTRA_CA_CERTS", "SSL_CERT_FILE", "GIT_SSL_CAINFO", "npm_config_registry"):
        monkeypatch.setenv(name, "kept")
    # Windows upper-cases the names in os.environ; npm reads them in any case.
    registry = "NPM_CONFIG_REGISTRY" if sys.platform == "win32" else "npm_config_registry"
    monkeypatch.setenv("npm_config_cache", "shared-by-everyone")
    calls: list = []
    target = tmp_path / "built"
    body = (site_dir / w.TASKS_NAME).read_bytes()
    w.fetch_site(target, run=fake_tools(body, calls))
    w.fetch_site(target, run=fake_tools(body, calls))  # its own folder may be replaced
    assert (target / "dist" / "index.html").read_text(encoding="utf-8") == "new page"
    assert w.load_site(target)["maze"] == WORD_B and (target / "LICENSE").is_file()
    assert ["npx", "--yes", "pnpm@10.28.0", "install", "--frozen-lockfile", "--ignore-scripts"] in [c for c, _ in calls]
    caches = [[v for k, v in kwargs["env"].items() if k.lower() == "npm_config_cache"]
              for cmd, kwargs in calls if cmd[0] == "npx"]  # install and build, twice
    assert [len(names) for names in caches] == [1] * 4 and ["shared-by-everyone"] not in caches
    assert caches[0] == caches[1] != caches[2] == caches[3], "two builds at once must not share an npm cache"
    assert all({"core.autocrlf=false", "core.eol=lf"} <= set(cmd) for cmd, _ in calls if "checkout" in cmd)
    for cmd, kwargs in calls:
        env = kwargs["env"]
        assert "fake-test-key" not in env.values() and kwargs["timeout"] > 0, cmd
        assert env["HTTPS_PROXY"] == env["NODE_EXTRA_CA_CERTS"] == env[registry] == "kept"
        assert env["SSL_CERT_FILE"] == env["GIT_SSL_CAINFO"] == "kept"
    assert not list(tmp_path.glob(".webgames-new-*"))


@pytest.mark.parametrize("wrong", ["commit", "tasks", "folder"])
def test_fetch_refuses(site_dir: Path, tmp_path: Path, monkeypatch, wrong) -> None:
    monkeypatch.setattr(w.shutil, "which", lambda name: name)
    target = tmp_path / "built"
    body = (site_dir / w.TASKS_NAME).read_bytes()
    if wrong == "folder":
        target.mkdir()
        (target / "mine.txt").write_text("keep", encoding="utf-8")
    calls: list = []
    run = fake_tools(b"changed" if wrong == "tasks" else body, calls, head="0" * 40 if wrong == "commit" else w.SOURCE_COMMIT)
    with pytest.raises(w.WebGamesError):
        w.fetch_site(target, run=run)
    assert not any("vite" in cmd for cmd, _ in calls)
    assert not (target / "dist").exists()
    assert wrong != "folder" or (target / "mine.txt").read_text(encoding="utf-8") == "keep"


def _fetching(answers: list, calls: list):
    """git whose fetches give ``answers`` in turn: an error text, "stall", or "" for success. As the real git, one killed
    halfway leaves ``shallow.lock`` behind, and a fetch that finds it fails."""
    def run(cmd, **kwargs):
        if "fetch" not in cmd:
            return subprocess.CompletedProcess(cmd, 0, "", "")
        calls.append(kwargs["timeout"])
        answer, lock = answers[len(calls) - 1], Path(kwargs["cwd"]) / "shallow.lock"
        if lock.exists():
            return subprocess.CompletedProcess(cmd, 128, "", "fatal: Unable to create 'shallow.lock': File exists.")
        if answer == "stall":
            lock.touch()
            raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])
        return subprocess.CompletedProcess(cmd, 128 if answer else 0, "", answer)

    return run


BUSY = "fatal: unable to access 'https://github.com/x/': The requested URL returned error: 503"


@pytest.mark.parametrize("first", [
    BUSY, "stall", "fatal: unable to access 'https://github.com/x/': Could not resolve host: github.com",
    "error: RPC failed; curl 56 Recv failure: Connection was reset", "fatal: early EOF",
    "GnuTLS recv error (-110): The TLS connection was non-properly terminated.",
    "gnutls_handshake() failed: The TLS connection was non-properly terminated.",
    "OpenSSL SSL_connect: SSL_ERROR_SYSCALL in connection to github.com:443",
    "curl 92 HTTP/2 stream 5 was not closed cleanly: CANCEL (err 8)", "remote: Internal Server Error",
    "error: RPC failed; curl 18 transfer closed with outstanding read data remaining",
    "fatal: unable to access 'https://github.com/x/': The requested URL returned error: 408",
    "error:0A000126:SSL routines::unexpected eof while reading", "fatal: expected 'packfile'",
    "schannel: failed to receive handshake, SSL/TLS connection failed"])
def test_a_busy_or_dropped_source_download_is_tried_again(tmp_path: Path, monkeypatch, first) -> None:
    waits: list = []
    monkeypatch.setattr(w.shutil, "which", lambda name: name)
    monkeypatch.setattr(w.time, "sleep", waits.append)
    calls: list = []
    assert w._fetch_source(tmp_path, _fetching([first, ""], calls)) == tmp_path / "try2"
    assert len(calls) == 2 and waits == [w.FETCH_WAITS[0]]
    assert all(0 < timeout <= w.FETCH_TRY_S for timeout in calls)


@pytest.mark.parametrize("answer", [
    "fatal: remote error: upload-pack: not our ref 0c1", "remote: Repository not found.",
    "fatal: unable to access 'https://github.com/x/': The requested URL returned error: 403",
    "The requested URL returned error: 403\nfatal: the remote end hung up unexpectedly",
    "fatal: write error: No space left on device\nfatal: early EOF",
    "server certificate verification failed. CAfile: none CRLfile: none",
    "fatal: unable to access 'https://github.com/x/': SSL certificate problem: unable to get local issuer certificate"])
def test_a_refused_source_download_fails_at_once(tmp_path: Path, monkeypatch, answer) -> None:
    monkeypatch.setattr(w.shutil, "which", lambda name: name)
    monkeypatch.setattr(w.time, "sleep", lambda s: pytest.fail("waited"))
    calls: list = []
    with pytest.raises(w.WebGamesError):
        w._fetch_source(tmp_path, _fetching([answer], calls))
    assert len(calls) == 1


def test_a_source_download_that_stays_busy_ends_within_its_limits(tmp_path: Path, monkeypatch) -> None:
    clock = [0.0]
    monkeypatch.setattr(w.shutil, "which", lambda name: name)
    monkeypatch.setattr(w.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(w.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    calls: list = []
    with pytest.raises(w.WebGamesError, match="503"):
        w._fetch_source(tmp_path, _fetching([BUSY] * 9, calls))
    assert len(calls) == len(w.FETCH_WAITS) + 1
    monkeypatch.setattr(w, "GIT_TIMEOUT_S", 100.0)  # stalled tries use up the time, and none runs past it
    clock[0], calls = 0.0, []
    stalled = _fetching(["stall"] * 9, calls)

    def run(cmd, **kwargs):
        clock[0] += kwargs["timeout"] if "fetch" in cmd else 0
        return stalled(cmd, **kwargs)

    second = tmp_path / "second"
    second.mkdir()
    with pytest.raises(w.WebGamesError, match="did not finish"):
        w._fetch_source(second, run)
    assert calls == [90.0, 5.0] and clock[0] <= 100.0


def test_a_failed_command_is_named_without_its_settings(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(w.shutil, "which", lambda name: name)

    def failed(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, "", "boom")

    with pytest.raises(w.WebGamesError, match="'git checkout --quiet FETCH_HEAD' exited 1: boom"):
        w._call(["git", "-c", "core.eol=lf", "checkout", "--quiet", "FETCH_HEAD"], tmp_path, 1.0, failed)


# -- the saved copy of the source (KAN-679): real git on a small made-up upstream; only npm is faked ------------


def _upstream(tmp_path: Path, monkeypatch) -> list[str]:
    """Two commits of a made-up upstream; the pinned one is the first, not the tip."""
    repo = tmp_path / "upstream"
    (repo / "webgames").mkdir(parents=True)
    (repo / w.TASKS_PATH).parent.mkdir(parents=True)
    (repo / w.TASKS_PATH).write_bytes(b"{}\n")
    (repo / "webgames" / "package.json").write_bytes(b"{}\n")

    def git(*args: str) -> str:
        return subprocess.run(["git", "-c", "core.autocrlf=false", "-c", "user.name=t",
                               "-c", "user.email=t@example.invalid", *args], cwd=repo, capture_output=True,
                              text=True, timeout=60, check=True).stdout.strip()

    git("init", "--quiet")
    commits = []
    for text in (b"pinned", b"newer"):
        (repo / "LICENSE").write_bytes(text)
        git("add", "-A")
        git("commit", "--quiet", "-m", text.decode())
        commits.append(git("rev-parse", "HEAD"))
    monkeypatch.setattr(w, "SOURCE_REPO", str(repo))
    monkeypatch.setattr(w, "SOURCE_COMMIT", commits[0])
    monkeypatch.setattr(w, "TASKS_SHA256", hashlib.sha256(b"{}\n").hexdigest())
    monkeypatch.setattr(w, "FETCH_WAITS", (0.0, 0.0))
    real = w.shutil.which
    monkeypatch.setattr(w.shutil, "which", lambda name: "npx" if name == "npx" else real(name))
    return commits


def _downloads(calls: list, answers: tuple = ()):
    """The real git; a download of the source is counted in ``calls`` and answered by ``answers`` first."""
    def run(cmd, **kwargs):
        if "vite" in cmd:
            (Path(kwargs["cwd"]) / "dist").mkdir()
            (Path(kwargs["cwd"]) / "dist" / "index.html").write_text("page", encoding="utf-8")
        if cmd[0] == "npx":
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if "fetch" in cmd:
            calls.append(cmd)
            if len(calls) <= len(answers):
                return subprocess.CompletedProcess(cmd, 128, "", answers[len(calls) - 1])
        return subprocess.run(cmd, **kwargs)

    return run


def _saved_copy(tmp_path: Path) -> Path:
    saved, calls = tmp_path / "saved" / "webgames.pack", []
    w.save_source(saved, run=_downloads(calls))
    assert saved.is_file() and len(calls) == 1
    return saved


def test_the_page_is_built_from_the_saved_copy_when_the_download_always_fails(tmp_path: Path, monkeypatch) -> None:
    _upstream(tmp_path, monkeypatch)
    saved, calls = _saved_copy(tmp_path), []
    w.fetch_site(tmp_path / "site", run=_downloads(calls, ("returned error: 503",) * 9), saved_file=saved)
    assert calls == [] and (tmp_path / "site" / "LICENSE").read_bytes() == b"pinned"


@pytest.mark.parametrize("how", ["changed", "truncated", "wrong-commit", "file-missing"])
def test_a_bad_saved_source_is_not_used_and_the_download_is(tmp_path: Path, monkeypatch, capsys, how) -> None:
    commits = _upstream(tmp_path, monkeypatch)
    saved, calls = _saved_copy(tmp_path), []
    data = saved.read_bytes()
    if how == "changed":
        middle = len(data) // 2
        saved.write_bytes(data[:middle] + bytes([data[middle] ^ 0xFF]) + data[middle + 1:])
    elif how == "truncated":
        saved.write_bytes(data[: len(data) // 2])
    else:
        tree = subprocess.run(["git", "rev-parse", f"{commits[0]}^{{tree}}"], cwd=tmp_path / "upstream",
                              capture_output=True, text=True, check=True).stdout.strip()
        wanted = [commits[1]] if how == "wrong-commit" else [commits[0], tree]
        saved.write_bytes(subprocess.run(["git", "pack-objects", "-q", "--stdout"], cwd=tmp_path / "upstream",
                                         input="".join(f"{i}\n" for i in wanted).encode(), capture_output=True,
                                         check=True).stdout)
    w.fetch_site(tmp_path / "site", run=_downloads(calls), saved_file=saved)
    assert len(calls) == 1 and "is not good" in capsys.readouterr().err
    assert (tmp_path / "site" / "LICENSE").read_bytes() == b"pinned"
    w.fetch_site(tmp_path / "again", run=_downloads(calls), saved_file=saved)  # the download mended the copy
    assert len(calls) == 1


def test_a_busy_server_is_waited_out_and_a_refusal_is_not_before_a_copy_is_saved(tmp_path: Path, monkeypatch) -> None:
    _upstream(tmp_path, monkeypatch)
    saved, calls = tmp_path / "webgames.pack", []
    w.save_source(saved, run=_downloads(calls, ("returned error: 503", "returned error: 429")))
    assert len(calls) == 3 and saved.is_file()
    saved.unlink()
    calls.clear()
    with pytest.raises(w.WebGamesError, match="403"):
        w.save_source(saved, run=_downloads(calls, ("returned error: 403",) * 3))
    assert len(calls) == 1 and not saved.exists()


def test_fetch_source_only_keeps_a_copy_and_a_failed_save_is_only_a_warning(tmp_path: Path, monkeypatch,
                                                                            capsys) -> None:
    _upstream(tmp_path, monkeypatch)
    saved = tmp_path / "saved" / "webgames.pack"
    assert w.main(["fetch", "--source-only", "--saved-file", str(saved)]) == 0 and saved.is_file()
    assert w.main(["fetch", "--source-only", "--saved-file", str(saved)]) == 0
    assert "using the saved copy" in capsys.readouterr().out
    (tmp_path / "in-the-way").write_text("a file, not a folder", encoding="utf-8")
    assert w.main(["fetch", "--source-only", "--saved-file", str(tmp_path / "in-the-way" / "x.pack")]) == 0
    assert "could not save a copy" in capsys.readouterr().err
    for argv in (["fetch"], ["fetch", "--source-only"]):
        with pytest.raises(SystemExit):
            w.main(argv)


def test_ci_builds_the_page_on_the_same_node_as_the_paid_workflow() -> None:
    yaml = pytest.importorskip("yaml")
    folder = Path(__file__).resolve().parents[2] / ".github" / "workflows"
    versions = []
    for name, job in (("ci.yml", "browser-e2e"), ("webgames.yml", "build-site")):
        steps = yaml.safe_load((folder / name).read_text(encoding="utf-8"))["jobs"][job]["steps"]
        versions.append([s["with"]["node-version"] for s in steps if "setup-node" in str(s.get("uses"))])
    assert versions[0] == versions[1] and len(versions[0]) == 1


# -- the cost record (KAN-521) -------------------------------------------------------------------------


def test_a_report_saves_each_tasks_usage_and_the_list_prices(site_dir: Path, tasks_file: Path, tmp_path: Path) -> None:
    def run(cmd, **kwargs):
        done = fake_operon(["x"])(cmd, **kwargs)
        usage = {"model": "gemini-3.6-flash", "input_tokens": 100, "output_tokens": 5, "estimated_cost_usd": 0.01,
                 "request_count": 2}
        (Path(kwargs["env"]["OPERON_RUNS_ROOT"]) / RUN_ID / "step_1" / "policy_usage.json").write_text(
            json.dumps(usage), encoding="utf-8")
        return done

    report = _run_cli(site_dir, tasks_file, tmp_path / "out", run, "--only", "one")
    [row] = report["results"]
    assert (row["usage"]["calls"], row["usage"]["input_tokens"], row["usage"]["cost_usd"]) == (2, 100, 0.01)
    assert report["prices"]["gemini-3.6-flash"]["input"] > 0


@pytest.mark.parametrize("finished", [0, 1])
def test_a_task_cut_off_by_ctrl_c_is_saved_with_its_spend_and_in_no_count(site_dir: Path, tasks_file: Path,
                                                                          tmp_path: Path, finished: int) -> None:
    calls: list[int] = []
    ok = fake_operon([f"{WORD_A} {WORD_B}"], cost=0.25)

    def run(cmd, **kwargs):
        calls.append(1)
        if len(calls) <= finished:
            return ok(cmd, **kwargs)
        step = Path(kwargs["env"]["OPERON_RUNS_ROOT"]) / "feedface0000" / "step_1"
        step.mkdir(parents=True)
        (step / "policy_usage.json").write_text(json.dumps({"estimated_cost_usd": 0.5}), encoding="utf-8")
        raise KeyboardInterrupt

    out = tmp_path / "out"
    with pytest.raises(KeyboardInterrupt):
        w.main(["run", "--site", str(site_dir), "--tasks-file", str(tasks_file), "--out-dir", str(out)], run=run)
    report = json.loads(next(out.glob("webgames-*/webgames-*.json")).read_text(encoding="utf-8"))
    cut = report["results"][-1]
    assert (cut["cut_off"], cut["passed"], cut["status"], cut["steps"], cut["cost_usd"]) == (True, None, "error", 1, 0.5)
    assert cut["run_id"] == "feedface0000" and cut["usage"]["cost_usd"] == 0.5 and report["complete"] is False
    summary = report["summary"]
    assert (summary["tasks"], summary["passed"], summary["errors"], summary["timed_out"]) == (finished, finished, 0, 0)
    assert summary["success_rate"] == (1.0 if finished else None)
    assert (summary["mean_seconds"] is None) == (not finished)
    assert summary["by_cause"] == {} and sum(s["tasks"] for s in summary["by_skill"].values()) == finished
    assert summary["cost_usd"] == 0.5 + 0.25 * finished


def test_a_lost_call_counts_against_the_cap(site_dir: Path, tasks_file: Path, tmp_path: Path) -> None:
    """KAN-543: the first task's known cost is under the cap; the most its lost call can have cost is not."""
    operon = fake_operon(["x"])

    def run(cmd, **kwargs):
        done = operon(cmd, **kwargs)
        for path in (tmp_path / "out").rglob("*_usage.json"):
            path.write_text(json.dumps({"estimated_cost_usd": 0.0, "lost_calls": 1, "lost_call_max_usd": 1.0}))
        return done

    report = _run_cli(site_dir, tasks_file, tmp_path / "out", run, "--max-cost-usd", "0.5")
    assert report["budget_stop"] is True and len(report["results"]) == 1 and report["tasks_planned"] == 2
    assert report["summary"]["lost_calls"] == 1 and report["summary"]["cost_usd"] == 0


def test_kan_535_a_task_cut_off_mid_call_adds_the_reserve(site_dir: Path, tasks_file: Path, tmp_path: Path) -> None:
    """The first task's known $0.10 is under the $0.30 cap; with $0.25 for the call that left no usage it is not."""
    saved = fake_operon([None], status="running", cost=0.1)

    def run(cmd, **kwargs):
        done = saved(cmd, **kwargs)
        (Path(kwargs["env"]["OPERON_RUNS_ROOT"]) / RUN_ID / "step_2").mkdir()
        raise subprocess.TimeoutExpired(cmd, 1, output=done.stdout.encode())

    report = _run_cli(site_dir, tasks_file, tmp_path / "out", run, "--max-cost-usd", "0.3")
    [row] = report["results"]
    assert (row["cost_usd"], row["lost_calls"], row["lost_call_max_usd"]) == (0.1, 1, 0.25)
    assert report["budget_stop"] is True and report["tasks_planned"] == 2
    assert report["summary"]["lost_calls"] == 1 and report["summary"]["cost_usd"] == 0.1


@pytest.mark.skipif(sys.platform != "linux", reason="process groups, /proc and a script as the Python")
def test_kan_507_a_task_is_stopped_at_its_cost_cap(site_dir: Path, tasks_file: Path, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(bench_runner, "COST_POLL_S", 0.05)
    report = _run_cli(site_dir, tasks_file, tmp_path / "out", subprocess.run, "--only", "one", "--task-timeout", "8",
                      "--operon-python", fake_operon_python(tmp_path, 1.0), "--max-task-cost-usd", "0.5")
    row = report["results"][0]
    assert (row["cost_capped"], row["failure_cause"], row["status"]) == (True, "cost_limit", "failed")
    assert row["error"] == "stopped at the task's cost cap" and row["lost_calls"] == 1
    assert gone(int((tmp_path / "child.pid").read_text()))


def test_kan_685_a_report_that_cannot_be_saved_prints_its_scores(
        site_dir: Path, tasks_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    full_disk_report(monkeypatch, "webgames")
    out = tmp_path / "out"
    with pytest.raises(OSError, match="No space"):
        w.main(["run", "--site", str(site_dir), "--tasks-file", str(tasks_file), "--out-dir", str(out), "--only", "one"],
               run=fake_operon([WORD_A], cost=0.5))
    said = capsys.readouterr().out
    kept = printed_report(said)
    assert kept["summary"]["cost_usd"] == 0.5 and kept["results"][0]["task_id"] == "one"
    assert "PASSED one" in said and not list(out.rglob("*.tmp"))


def test_kan_708_the_summary_counts_calls_another_model_answered() -> None:
    row = {"skill": "s", "passed": True, "seconds": 1, "cost_usd": 0.1, "status": "passed", "failure_cause": None,
           "steps_without_usage": 0, "unreadable_usage_files": 0,
           "usage": {"answered_by": {"claude-sonnet-5-5": 2}}}
    summary = w.summarize([row, {**row, "usage": None}])
    assert (summary["answered_by"], summary["tasks_with_other_model"]) == ({"claude-sonnet-5-5": 2}, 1)
