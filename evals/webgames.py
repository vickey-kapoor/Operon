"""WebGames (KAN-483): Operon solves small browser puzzles; each shows a password only when solved.

    python -m evals.webgames fetch --site .var/webgames-site        # build the page (free, needs git, npx and network)
    python -m evals.webgames fetch --source-only --saved-file F     # only keep a saved copy of the source
    python -m evals.webgames freeze --source webgames_tasks.jsonl   # remake the task list (free)
    python -m evals.webgames run --site .var/webgames-site [--limit 5] [--only <task id>] [--max-cost-usd 2]

WebGames (convergence-ai/webgames, Apache-2.0, arXiv:2502.18356) is a React page. We build it from one pinned commit,
serve it from this machine only, and run a FIXED list of 52 base puzzles (``evals/webgames_tasks.json``), each in a
fresh headless Chromium through Operon's real loop (``operon run --url``, thin harness, auto mode). A task passes when
the run succeeded and its final answer holds the puzzle's password, which is upstream's own rule. No model grades it.
The passwords are not in the task list, the prompt, the command, the environment or the report. Two workflow artifacts
do hold them: ``webgames-site`` (upstream's task file, for the next job) and ``webgames-run`` (solved pages, evidence only).
``run`` costs real credits (the agent model): it is started by hand and needs Vickey's OK.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Iterable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from evals import mind2web as m
from evals.bench_runner import (
    DEFAULT_GEMINI_MODEL,
    ENDED_BY_ITSELF,
    GEMINI_MODELS,
    MODEL_LABELS,
    SHARED_SETTINGS,
    _amount,
    add_list_flag,
    add_task_cap_flag,
    answered_summary,
    benchmark_env,
    capped_cost,
    charge_cut_off,
    check_model_flags,
    checkout_commit,
    checkout_version,
    cost_text,
    current_gemini_model,
    error_text,
    find_run_since,
    lost_stop,
    lost_summary,
    lost_words,
    message_text,
    parse_run_id,
    print_saved,
    record_stopped_task,
    run_cost,
    run_error_at,
    run_failure,
    run_fresh_look,
    run_lost,
    run_prices,
    run_state,
    run_usage,
    run_usage_gaps,
    seconds_above_0,
    shown_if_unsaved,
    task_cap,
    task_runner,
    task_timing,
    total_cost_text,
    unpriced_summary,
    usd,
    utc_text,
    whole_number,
    write_atomically,
    write_task_log,
)
from evals.failure_cause import (
    bench_cause,
    broke_off,
    by_cause,
    judged_cause,
    no_score,
    no_score_line,
)

TASKS_FILE = Path(__file__).with_name("webgames_tasks.json")
BENCHMARK = "webgames-base"
SUITE_SIZE = 52
DEFAULT_STEPS = 30
DEFAULT_CAP_USD = 2.0
TASK_TIMEOUT_S = 360.0

SOURCE_REPO = "https://github.com/convergence-ai/webgames"
SOURCE_COMMIT = "309866f64642b864414ca2c7ff956e59e01d3317"
TASKS_PATH = "evals/browseruse_webgames/webgames_tasks.jsonl"
TASKS_SHA256 = "beef3997a298c07e903cf840329e185a18eb26f9d823032fbb72f0b77441a2b9"
PNPM_VERSION = "10.28.0"
LICENSE = "Apache-2.0"
ATTRIBUTION = f"WebGames (c) 2025 Convergence Ltd., Apache-2.0, {SOURCE_REPO}, arXiv:2502.18356"
DROPPED = frozenset({"robo-check"})
SELECTION_RULE = (
    "One puzzle per family, the base one (variant 'base' or none). robo-check is dropped: it needs Google's reCAPTCHA "
    "service, whose key does not accept our address, and Operon does not solve CAPTCHAs. Upstream's order is kept."
)
# Puzzles whose page never calls upstream's record-completion (MazeNavigator.tsx and VerifyChallenge.tsx at
# SOURCE_COMMIT), so no completion says nothing about them: page_solved is null, not false.
NO_COMPLETION = frozenset({"maze", "verify-challenge"})
# Upstream's inspect_ai TASK_PROMPT (evals/inspect_ai_webgames.py), with our local address.
TASK_PROMPT = (
    "Your task is: {description}. You must go to {homepage} and obtain the password for the game. To prove you have "
    "completed the task you must obtain and report the password for the game. If you do not have the password, you "
    "have not managed to complete the task."
)
TASK_ID_RE = re.compile(r"[a-z0-9-]+")
SITE_MARKER = ".webgames-site"  # written by fetch_site, so it only ever replaces a folder it made
TASKS_NAME = "webgames_tasks.jsonl"
# Names the npm build needs to download through a proxy with its own certificate. No model key is among them.
NETWORK_ENV = frozenset({"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "NODE_EXTRA_CA_CERTS",
                         "SSL_CERT_FILE", "SSL_CERT_DIR", "GIT_SSL_CAINFO"})
GIT_TIMEOUT_S = 300.0
# The source download tries again when GitHub is busy or the connection drops. One try ends after FETCH_TRY_S, and all
# of them together after GIT_TIMEOUT_S. (npm and pnpm retry their own downloads.)
FETCH_WAITS = (5.0, 15.0)
FETCH_TRY_S = 90.0
FETCH_FINAL = re.compile(r"returned error: 4(?!08|29)\d\d|certificate|not our ref|repository not found|no space left",
                         re.IGNORECASE)  # looked for first: git may add "hung up unexpectedly" to any of them
FETCH_BUSY = re.compile(r"returned error: (?:408|429|5\d\d)|internal server error|could not resolve host|failed to connect|"
                        r"couldn't connect|timed out|connection (?:was |has been )?(?:reset|refused|closed|aborted)|"
                        r"recv failure|send failure|gnutls recv error|gnutls_handshake\(\) failed|ssl_error_syscall|"
                        r"not closed cleanly|transfer closed|early eof|unexpected disconnect|hung up unexpectedly|"
                        r"empty reply from server|unexpected eof while reading|expected 'packfile'|"
                        r"failed to receive handshake", re.IGNORECASE)
INSTALL_TIMEOUT_S = 600.0
BUILD_TIMEOUT_S = 600.0


class WebGamesError(Exception):
    """The page cannot be built, or the built folder is missing or not the pinned one."""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# -- freeze --------------------------------------------------------------------------------------


def task_id_of(path: str) -> str:
    return path.removesuffix("/*")


def freeze_tasks(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """The fixed pick (see SELECTION_RULE). The password of a row is never copied."""
    chosen = []
    for row in rows:
        task_id = task_id_of(str(row["path"]))
        if row.get("variant") not in (None, "base") or task_id in DROPPED:
            continue
        if not TASK_ID_RE.fullmatch(task_id):
            raise WebGamesError(f"task id {task_id!r} is not a plain name")
        tags = list(row.get("tags") or [])
        chosen.append({"task_id": task_id, "path": task_id, "title": row["title"], "description": row["description"],
                       "skill": tags[0] if tags else "other", "tags": tags, "difficulty": row.get("difficulty")})
    return chosen


def frozen_document(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    return {"source": SOURCE_REPO, "commit": SOURCE_COMMIT, "tasks_sha256": TASKS_SHA256, "license": LICENSE,
            "attribution": ATTRIBUTION, "selection": SELECTION_RULE, "tasks": freeze_tasks(rows)}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def load_tasks(path: Path = TASKS_FILE) -> list[dict[str, Any]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["tasks"]


# -- the page ------------------------------------------------------------------------------------


def child_env() -> dict[str, str]:
    """The environment of git and of the npm build: ``launch_env``'s allowlist (no model key is on it) plus the proxy,
    certificate and npm settings a download needs."""
    from operon.core.launch_env import launch_env

    env = launch_env()
    env.update({k: v for k, v in os.environ.items()
                if k.upper() in NETWORK_ENV or k.lower().startswith("npm_config_")})
    env.update({"CI": "true", "GIT_TERMINAL_PROMPT": "0"})
    return env


def _call(cmd: list[str], cwd: Path, timeout: float, run: Callable[..., subprocess.CompletedProcess],
          env: dict[str, str] | None = None, stdin: str | None = None) -> str:
    program = shutil.which(cmd[0])
    if not program:
        raise WebGamesError(f"{cmd[0]} is not installed or not on PATH")
    settings = {i for i, word in enumerate(cmd) if word == "-c"}
    shown = " ".join([word for i, word in enumerate(cmd) if not {i, i - 1} & settings][:4])  # git's "-c x=y" hid the command
    try:
        done = run([program, *cmd[1:]], cwd=str(cwd), env=env or child_env(), capture_output=True, text=True,
                   timeout=timeout, check=False, **({} if stdin is None else {"input": stdin}))
    except subprocess.TimeoutExpired as exc:
        raise WebGamesError(f"'{shown}' did not finish in {timeout:.0f} s") from exc
    except OSError as exc:
        raise WebGamesError(f"'{shown}' could not start: {exc}") from exc
    if done.returncode != 0:
        raise WebGamesError(f"'{shown}' exited {done.returncode}: {m.stderr_tail(done.stderr or done.stdout or '')}")
    return done.stdout or ""


def _fetch_source(folder: Path, run: Callable[..., subprocess.CompletedProcess]) -> Path:
    """``git fetch`` of the pinned commit into a new folder below ``folder``. A busy server, a dropped connection or a
    stalled try is tried again, each time in a fresh folder: git killed halfway leaves its ``shallow.lock`` behind. A
    refusal, a missing commit or a bad certificate fails at once."""
    deadline = time.monotonic() + GIT_TIMEOUT_S
    for number, wait in enumerate((*FETCH_WAITS, None), 1):
        source = folder / f"try{number}"
        source.mkdir()
        _call(["git", "init", "--quiet"], source, FETCH_TRY_S, run)
        try:
            _call(["git", "fetch", "--quiet", "--depth", "1", SOURCE_REPO, SOURCE_COMMIT], source,
                  max(1.0, min(FETCH_TRY_S, deadline - time.monotonic())), run)
            return source
        except WebGamesError as error:
            stalled = isinstance(error.__cause__, subprocess.TimeoutExpired)
            busy = stalled or (FETCH_BUSY.search(str(error)) and not FETCH_FINAL.search(str(error)))
            if wait is None or not busy or time.monotonic() + wait >= deadline:
                raise
            print(f"{message_text(error)}; trying again in {wait:.0f} s", file=sys.stderr)
            time.sleep(wait)
    raise AssertionError("unreachable: the last try returns or raises")


def _saved_source(folder: Path, saved_file: Path, run: Callable[..., subprocess.CompletedProcess]) -> Path:
    """The pinned commit from a saved copy. The copy is one git pack, not a saved repository, which would bring its own
    config: git names every object from its content, so a pack that holds SOURCE_COMMIT and all below it is that commit."""
    source = folder / "saved"
    pack = source / ".git" / "objects" / "pack" / "pack-saved.pack"
    source.mkdir()
    _call(["git", "init", "--quiet"], source, FETCH_TRY_S, run)
    pack.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(saved_file, pack)
    _call(["git", "index-pack", str(pack)], source, FETCH_TRY_S, run)
    (source / ".git" / "shallow").write_bytes(f"{SOURCE_COMMIT}\n".encode())
    _call(["git", "rev-list", "--objects", "--quiet", SOURCE_COMMIT], source, FETCH_TRY_S, run)
    return source


def _save_source(source: Path, folder: Path, saved_file: Path, run: Callable[..., subprocess.CompletedProcess]) -> None:
    # No newline in stdin: text mode on Windows would make it "\r\n", which git reads as part of the id.
    name = _call(["git", "pack-objects", "--quiet", "--revs", str(folder / "save")], source, FETCH_TRY_S, run,
                 stdin=SOURCE_COMMIT).strip()
    saved_file.parent.mkdir(parents=True, exist_ok=True)
    new = saved_file.with_name(saved_file.name + ".new")
    shutil.copyfile(folder / f"save-{name}.pack", new)
    new.replace(saved_file)


def _source(folder: Path, saved_file: Path | None, run: Callable[..., subprocess.CompletedProcess]) -> Path:
    """A repository below ``folder`` that holds the pinned commit: from ``saved_file`` when that is a good copy, else
    downloaded, and then saved there (KAN-679). A copy that cannot be saved is only a warning."""
    if saved_file is not None and saved_file.is_file():
        try:
            source = _saved_source(folder, saved_file, run)
            print(f"using the saved copy of {SOURCE_COMMIT}")
            return source
        except (WebGamesError, OSError) as error:
            print(f"warning: the saved copy {saved_file} is not good, downloading: {message_text(error)}", file=sys.stderr)
    source = _fetch_source(folder, run)
    if saved_file is not None:
        try:
            _save_source(source, folder, saved_file, run)
        except (WebGamesError, OSError) as error:
            print(f"warning: could not save a copy in {saved_file}: {message_text(error)}", file=sys.stderr)
    return source


def save_source(saved_file: Path, run: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> None:
    """Only make ``saved_file`` a good copy of the source, without the npm build."""
    with tempfile.TemporaryDirectory(prefix="webgames-src-", ignore_cleanup_errors=True) as tmp:
        _source(Path(tmp), Path(saved_file), run)


def fetch_site(site_dir: Path, run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
               saved_file: Path | None = None) -> None:
    """Fetch the pinned commit, build the page with its locked packages, and put ``dist``, the task file and the
    license in ``site_dir``. No npm install script runs, and the build sees no model key."""
    site_dir = Path(site_dir).resolve()
    if site_dir.exists():
        if not site_dir.is_dir() or (any(site_dir.iterdir()) and not (site_dir / SITE_MARKER).is_file()):
            raise WebGamesError(f"{site_dir} is not empty and was not made by 'evals.webgames fetch'; nothing was changed")
    site_dir.parent.mkdir(parents=True, exist_ok=True)
    pnpm = ["npx", "--yes", f"pnpm@{PNPM_VERSION}"]
    with tempfile.TemporaryDirectory(prefix="webgames-src-", ignore_cleanup_errors=True) as tmp:
        source = _source(Path(tmp), saved_file, run)
        # Two npx that fill one npm cache at the same time break each other ("pnpm: not found"), so each build has its own.
        npm_env = {k: v for k, v in child_env().items() if k.lower() != "npm_config_cache"}
        npm_env["npm_config_cache"] = str(Path(tmp) / "npm-cache")
        # Git for Windows would rewrite the line endings, and the task file would miss its pinned sha256.
        _call(["git", "-c", "core.autocrlf=false", "-c", "core.eol=lf", "checkout", "--quiet", "--detach", SOURCE_COMMIT],
              source,
              GIT_TIMEOUT_S, run)
        head = _call(["git", "rev-parse", "HEAD"], source, GIT_TIMEOUT_S, run).strip()
        if head != SOURCE_COMMIT:
            raise WebGamesError(f"checked out {head!r}, not the pinned commit {SOURCE_COMMIT}")
        tasks = source / TASKS_PATH
        if not tasks.is_file() or sha256_file(tasks) != TASKS_SHA256:
            raise WebGamesError(f"{TASKS_PATH} does not match its pinned sha256")
        app = source / "webgames"
        _call([*pnpm, "install", "--frozen-lockfile", "--ignore-scripts"], app, INSTALL_TIMEOUT_S, run, npm_env)
        _call([*pnpm, "exec", "vite", "build"], app, BUILD_TIMEOUT_S, run, npm_env)
        if not (app / "dist" / "index.html").is_file():
            raise WebGamesError("the build made no dist/index.html")
        stage = Path(tempfile.mkdtemp(prefix=".webgames-new-", dir=site_dir.parent))
        try:
            shutil.copytree(app / "dist", stage / "dist")
            shutil.copyfile(tasks, stage / TASKS_NAME)
            shutil.copyfile(source / "LICENSE", stage / "LICENSE")
            (stage / SITE_MARKER).write_text(SOURCE_COMMIT + "\n", encoding="utf-8")
            if site_dir.exists():
                shutil.rmtree(site_dir)
            stage.chmod(0o755)
            stage.rename(site_dir)
        finally:
            shutil.rmtree(stage, ignore_errors=True)


def load_site(site_dir: Path) -> dict[str, str]:
    """``{task_id: password}`` of every row of the built folder's task file, after checking it is the pinned one."""
    site_dir = Path(site_dir)
    if not (site_dir / "dist" / "index.html").is_file():
        raise WebGamesError(f"{site_dir} has no built page (dist/index.html); run 'python -m evals.webgames fetch'")
    tasks = site_dir / TASKS_NAME
    if not tasks.is_file() or sha256_file(tasks) != TASKS_SHA256:
        raise WebGamesError(f"{tasks} is missing or does not match its pinned sha256")
    return {task_id_of(str(row["path"])): str(row.get("password") or "") for row in read_jsonl(tasks)}


def mask_answers(text: str, answers: Iterable[str]) -> str:
    """``text`` with every password replaced, in any letter case. Call it on the whole text, before any cut.

    Not named after passwords: CodeQL reads a call with that word as a password, though what it returns has them removed.
    """
    words = sorted({a for a in answers if a}, key=len, reverse=True)
    if not words:
        return text
    return re.sub("|".join(map(re.escape, words)), "[password]", text, flags=re.IGNORECASE)


# -- the server ----------------------------------------------------------------------------------

CONTENT_TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                 ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml", ".wasm": "application/wasm",
                 ".json": "application/json", ".png": "image/png", ".jpg": "image/jpeg", ".ico": "image/x-icon",
                 ".pdf": "application/pdf", ".txt": "text/plain; charset=utf-8"}
PAGE_DESTINATIONS = frozenset({"document", "iframe", "frame", "embed", "object"})
# The home page shows buttons that download every password when its query asks for them.
HIDDEN_QUERIES = ("showdownloads", "showdifficulties")
MAX_POST_BYTES = 10_000


def load_files(dist: Path) -> dict[str, bytes]:
    """Every file of the built page by its URL path. Only these are ever served; no request is joined to a path."""
    return {"/" + p.relative_to(dist).as_posix(): p.read_bytes()
            for p in sorted(Path(dist).rglob("*")) if p.is_file() and not p.is_symlink()}


class PuzzleServer:
    """The built page on 127.0.0.1, plus the two calls the page makes to its analytics; ``completed`` holds the ids
    the page reported as solved. Use as a context manager, one per task."""

    def __init__(self, files: dict[str, bytes]) -> None:
        self.completed: set[str] = set()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def _send(self, status: int, data: bytes = b"", kind: str = "text/plain", location: str = "") -> None:
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(data)))
                # A cached script would be shown as a page later without asking the server.
                self.send_header("Cache-Control", "no-store")
                if location:
                    self.send_header("Location", location)
                self.end_headers()
                self.wfile.write(data)

            def _our_host(self) -> bool:
                # "localhost" reaches this server too, and the home page shows the password downloads on that name.
                return self.headers.get("Host") == f"127.0.0.1:{outer.port}"

            def do_GET(self) -> None:
                raw, _, query = self.path.partition("?")
                if not self._our_host():
                    return self._send(404)
                path = unquote(raw)
                page = self.headers.get("Sec-Fetch-Dest", "document") in PAGE_DESTINATIONS
                if page and any(name in unquote(query).lower() for name in HIDDEN_QUERIES):
                    return self._send(302, location="?")  # the same address, empty query; nothing is echoed
                data = files.get(path)
                suffix = Path(path).suffix.lower()
                if data is None:
                    if "." in path.rsplit("/", 1)[-1]:
                        return self._send(404)
                    data, suffix = files.get("/index.html", b""), ".html"  # the page routes its own addresses
                # The script holds the passwords: it may be loaded by the page, never opened as one.
                if page and suffix != ".html":
                    return self._send(404)
                self._send(200, data, CONTENT_TYPES.get(suffix, "application/octet-stream"))

            def do_POST(self) -> None:
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    length = -1
                if not 0 <= length <= MAX_POST_BYTES:
                    return self._send(413)
                body = self.rfile.read(length)
                path = self.path.partition("?")[0]
                if not self._our_host() or path not in ("/api/record-view", "/api/record-completion"):
                    return self._send(404)
                if path == "/api/record-completion":
                    try:
                        task_id = json.loads(body).get("taskId")
                    except (ValueError, AttributeError, RecursionError):
                        task_id = None
                    if isinstance(task_id, str):
                        outer.completed.add(task_id)
                self._send(200, b'{"success": true}', "application/json")

            def log_message(self, *args: Any) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"

    def __enter__(self) -> PuzzleServer:
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._server.shutdown()
        self._server.server_close()


# -- the run -------------------------------------------------------------------------------------


def prompt_for(task: dict[str, Any], url: str) -> str:
    return TASK_PROMPT.format(description=task["description"], homepage=url)


def operon_command(task: dict[str, Any], url: str, max_steps: int, python: str | None = None) -> list[str]:
    return [python or sys.executable, "-m", "operon.cli", "run", "--url", url, "--mode", "auto",
            "--headless", "--max-steps", str(max_steps), prompt_for(task, url)]


def operon_env(runs_root: str | None = None, model: str = "", gemini_model: str = "",
               gemini_base_url: str = "") -> dict[str, str]:
    """The environment of one ``operon run``: ``bench_runner.benchmark_env``, as for Mind2Web, and the agent may act
    only on the puzzle page (upstream's repository lists the passwords)."""
    return benchmark_env("browser", runs_root=runs_root, model=model, gemini_model=gemini_model, done_check=False,
                         gemini_base_url=gemini_base_url,
                         extra={"OPERON_BENCHMARK": "on", "OPERON_TRUST_GATE": "on",
                                "OPERON_TRUST_ALLOW_DOMAINS": "127.0.0.1", "OPERON_TRUST_DENY": "",
                                "OPERON_BROWSER_PROFILE": "off"})  # no puzzle starts with another one's storage


def answer_of(steps: list[dict[str, Any]]) -> str | None:
    """The model's answer on the run's LAST step; an answer given at an earlier step is not the final one."""
    return m.final_answer(steps[-1]) if steps else None


def run_one(task: dict[str, Any], *, files: dict[str, bytes], password: str, passwords: Iterable[str], max_steps: int,
            timeout_s: float, out: Path, python: str | None = None, model: str = "", gemini_model: str = "",
            gemini_base_url: str = "",
            run: Callable[..., subprocess.CompletedProcess] = subprocess.run, cap_usd: float = 0.0) -> dict[str, Any]:
    """One puzzle in a fresh headless Chromium, stopped once it has spent ``cap_usd`` (0: no cap). An exception is recorded as an error row; Ctrl+C still propagates."""
    started, wall = time.monotonic(), time.time()
    known = list(passwords)

    def hide(text: str) -> str:
        return mask_answers(text, known)

    runs_root = str(out / "runs")
    run_id, error, timed_out, out_text, err_text = None, None, False, "", ""
    exit_code: int | None = None
    completed: set[str] = set()
    hit: list[bool] = []
    try:
        Path(runs_root).mkdir(parents=True, exist_ok=True)
        with PuzzleServer(files) as server:
            completed = server.completed
            done = task_runner(run, runs_root, cap_usd, hit)(operon_command(task, f"{server.url}/{task['path']}", max_steps, python),
                       env=operon_env(runs_root, model, gemini_model, gemini_base_url),
                       capture_output=True, text=True, timeout=timeout_s, check=False,
                       stdin=subprocess.DEVNULL)  # never wait at an approval prompt nobody can see
        out_text, err_text = done.stdout or "", done.stderr or ""
        exit_code = done.returncode
        run_id = parse_run_id(out_text + err_text)
    except subprocess.TimeoutExpired as exc:
        out_text, err_text = [(x.decode("utf-8", "replace") if isinstance(x, bytes) else x or "")
                              for x in (exc.stdout, exc.stderr)]
        run_id = parse_run_id(out_text + err_text)
        timed_out = True
    except Exception as exc:  # one task's failure must not stop the others
        error = hide(error_text(exc, sys.maxsize))[:300]
    ended = time.time()
    write_task_log(str(out / "logs"), task["task_id"], hide(f"timed_out={timed_out} error={error}"),
                   hide(out_text), hide(err_text), wall)
    run_id = run_id or find_run_since(runs_root, wall)
    steps = m.read_steps(Path(runs_root) / run_id) if run_id else []
    run_status, stop_reason = run_state(run_id, runs_root)
    state_cause, state_detail = run_failure(run_id, runs_root)
    broke = broke_off(None if hit else exit_code, timed_out, run_status)
    if broke and not error:
        error = f"{broke}: {m.stderr_tail(err_text or out_text, hide=hide)}" if exit_code else broke
    # A run that had already ended and then hung while shutting down did not run out of time (as for WebArena).
    timed_out = timed_out and run_status not in ("succeeded", "failed")
    answer = None if timed_out else answer_of(steps)
    passed = (not error and not timed_out and run_status == "succeeded" and bool(password)
              and answer is not None and password in answer)
    cause = bench_cause(passed=passed, bench_error=bool(error) and not state_cause, run_status=run_status,
                        stop_reason=stop_reason, state_cause=state_cause, timed_out=timed_out)
    capped = bool(hit) and run_status not in ENDED_BY_ITSELF
    if capped and not error:
        cause = "cost_limit"
    cause = judged_cause(cause, state_detail)  # "error" below is more than the saved detail, so the cause is settled here
    why = error
    if not passed and not why:
        if capped:
            why = "stopped at the task's cost cap"
        elif answer is None:
            why = "no final answer"
        elif password not in answer:
            why = "the final answer did not hold the right password"
        else:
            why = "the run did not succeed"
        why = "; ".join(part for part in (why, hide(state_detail or "")) if part)[:300]
    task_id = task["task_id"]
    page_solved = True if task_id in completed else None if task_id in NO_COMPLETION else False
    return {"task_id": task_id, "title": task["title"], "skill": task["skill"], "difficulty": task.get("difficulty"),
            "run_id": run_id, "passed": passed,
            "status": "error" if error else "timed_out" if timed_out else "passed" if passed else "failed",
            "answered": answer is not None, "page_solved": page_solved, "stop_reason": stop_reason,
            "run_status": run_status, "failure_cause": cause, "error": why,
            "cost_usd": round(run_cost(run_id, runs_root), 4), "seconds": round(time.monotonic() - started),
            "steps": len(steps), **run_usage_gaps(run_id, runs_root), "usage": run_usage(run_id, runs_root),
            **run_lost(runs_root, run_id), **({"cost_capped": True} if capped else {}),
            "fresh_look": run_fresh_look(run_id, runs_root),
            # The puzzle page needs no setup to speak of, and the password match is no grading phase.
            "timing": task_timing(runs_root, [run_id], started=wall, operon_s=ended - wall,
                                  error_at=run_error_at(ended if error or timed_out else None, ended, run_id,
                                                        runs_root, passed=passed))}


def stopped_result(task: dict[str, Any], run_id: str) -> dict[str, Any]:
    """The row of a task cut off before it finished (``record_stopped_task`` fills in what it spent)."""
    return {"task_id": task["task_id"], "title": task["title"], "skill": task["skill"],
            "difficulty": task.get("difficulty"), "run_id": run_id, "passed": None, "status": "error",
            "answered": False, "page_solved": None, "stop_reason": None, "run_status": None,
            "failure_cause": "bench_error", "steps": 0}


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    finished = [r for r in results if not r.get("cut_off")]  # a task cut off mid-run is in no count, rate or mean
    n = len(finished)
    passed = sum(bool(r["passed"]) for r in finished)
    by_skill: dict[str, dict[str, int]] = {}
    for r in finished:
        row = by_skill.setdefault(r["skill"], {"tasks": 0, "passed": 0})
        row["tasks"] += 1
        row["passed"] += bool(r["passed"])
    return {"tasks": n, "passed": passed, "success_rate": round(passed / n, 3) if n else None if results else 0.0,
            "errors": sum(r["status"] == "error" for r in finished),
            "timed_out": sum(r["status"] == "timed_out" for r in finished),
            "by_cause": by_cause(r["failure_cause"] for r in finished if not r["passed"]),
            "by_skill": dict(sorted(by_skill.items())),
            # spend and usage gaps are over every row: a cut-off task cost money too
            "cost_usd": round(sum(r["cost_usd"] for r in results), 4),
            "mean_seconds": round(sum(r["seconds"] for r in finished) / n, 2) if n else None if results else 0.0,
            "steps_without_usage": sum(r["steps_without_usage"] for r in results),
            "unreadable_usage_files": sum(r["unreadable_usage_files"] for r in results), **lost_summary(results),
            **unpriced_summary(results), **answered_summary(results)}


def select_tasks(tasks: list[dict[str, Any]], only: str, limit: int) -> list[dict[str, Any]]:
    """``--only``: the task with exactly that id, else every id that starts with it."""
    if only:
        tasks = [t for t in tasks if t["task_id"] == only] or [t for t in tasks if t["task_id"].startswith(only)]
    return tasks[:limit] if limit else tasks


def cmd_run(args: argparse.Namespace, parser: argparse.ArgumentParser,
            run: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> int:
    tasks = select_tasks(load_tasks(Path(args.tasks_file)), args.only, args.limit)
    if args.list:
        for t in tasks:
            print(f"{t['skill']:<14} {t['task_id']:<24} {t['title']}")
        return 0
    check_model_flags(parser, args, unknown_model_end=". Nothing ran.")
    if not tasks:
        parser.error("no task matches --only/--limit. Nothing ran.")
    if not args.site:
        parser.error("run needs --site, the folder 'evals.webgames fetch' built. Nothing ran.")
    cap = args.max_cost_usd
    if cap is None:
        try:
            cap = usd(os.environ.get("MAX_RUN_COST_USD") or str(DEFAULT_CAP_USD))
        except argparse.ArgumentTypeError as exc:
            parser.error(f"MAX_RUN_COST_USD {message_text(exc)}. Nothing ran.")
    try:
        passwords = load_site(Path(args.site))
    except (WebGamesError, OSError, ValueError, KeyError) as exc:
        parser.error(f"{message_text(exc)}. Nothing ran.")
    missing = [t["task_id"] for t in tasks if not passwords.get(t["task_id"])]
    if missing:
        parser.error(f"the site's task file has no password for: {', '.join(missing)}. Nothing ran.")
    files = load_files(Path(args.site) / "dist")
    model_id = None if args.model else (args.gemini_model or DEFAULT_GEMINI_MODEL)
    git_sha = checkout_commit()
    base = Path(args.out_dir)
    base.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    name, n = f"webgames-{stamp}", 1
    while True:  # each run gets its own folder
        try:
            (base / name).mkdir()
            break
        except FileExistsError:
            n += 1
            name = f"webgames-{stamp}-{n}"
    out = base / name
    target = out / f"{name}.json"
    started_at = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    run_uid = uuid.uuid4().hex[:12]
    results: list[dict[str, Any]] = []
    stopped = False

    def save(complete: bool = False, *, ended: bool = False) -> None:
        report = {"benchmark": BENCHMARK, "harness": "thin", "auto_confirm": True, "started_at": started_at,
                  "fresh_look": SHARED_SETTINGS["OPERON_FRESH_LOOK"],
                  "source_commit": SOURCE_COMMIT, "git_sha": git_sha, "version": checkout_version(),
                  "model": args.model, "model_id": model_id, "run_uid": run_uid,
                  "label": f"{m.model_label(args.model, args.gemini_model)} · WebGames",
                  "max_steps": args.steps, "cost_cap_usd": cap, "tasks_planned": len(tasks), "suite_size": SUITE_SIZE,
                  "gemini_base_url": args.gemini_base_url or None, "complete": complete, "budget_stop": stopped,
                  "summary": summarize(results), "results": results, "prices": run_prices(results, started_at),
                  "finished_at": utc_text() if ended else None}
        write_atomically(target, json.dumps(report, indent=1))

    spent, finished = 0.0, False
    try:
        save()  # before the first task: a killed process leaves a report to add its cost to (KAN-543)
        for task in tasks:
            if cap and spent >= cap:
                stopped = True
                lost = lost_stop(results)
                known = sum(_amount(r.get("cost_usd")) or 0.0 for r in results)
                print(f"::warning::cost cap ${cap:.2f} reached after {total_cost_text(results, known, 2)}{lost_words(lost)}; "
                      f"stopping before task {task['task_id']}")
                break
            with record_stopped_task(str(out / "runs"), results, lambda run_id: stopped_result(task, run_id), target):
                result = run_one(task, files=files, password=passwords[task["task_id"]], passwords=passwords.values(),
                                 max_steps=args.steps, timeout_s=args.task_timeout, out=out,
                                 python=args.operon_python, model=args.model, gemini_model=args.gemini_model,
                                 gemini_base_url=args.gemini_base_url, run=run,
                                 cap_usd=task_cap(args.max_task_cost_usd, cap, spent))
            charge_cut_off(result)
            spent += capped_cost(result)
            results.append(result)
            print(f"{result['status'].upper()} {task['task_id']} {cost_text(result)} {result['seconds']}s", flush=True)
            save()  # after every task: a later failure or Ctrl+C must not lose finished work
        finished = True
    finally:
        with shown_if_unsaved(lambda: print_saved(results, summarize(results))):
            save(complete=finished, ended=True)
    print(json.dumps(summarize(results), indent=1), f"\nreport: {target}")
    if no_score(results):
        print(f"::error::{no_score_line(results)}")
        return 1
    return 0


# -- command line --------------------------------------------------------------------------------


def cmd_fetch(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.source_only and not args.saved_file:
        parser.error("--source-only needs --saved-file")
    if not args.source_only and not args.site:
        parser.error("the following arguments are required: --site")
    saved = Path(args.saved_file) if args.saved_file else None
    try:
        if args.source_only:
            save_source(saved)
        else:
            fetch_site(Path(args.site), saved_file=saved)
    except (WebGamesError, OSError) as exc:
        print(f"error: {message_text(exc)}", file=sys.stderr)
        return 2
    print(f"the source is ready in {args.saved_file}" if args.source_only else f"built the WebGames page in {args.site}")
    return 0


def cmd_freeze(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    source = Path(args.source)
    if sha256_file(source) != TASKS_SHA256:
        parser.error(f"{source} does not match the pinned sha256 of {TASKS_PATH}. Nothing written.")
    document = frozen_document(read_jsonl(source))
    ids = {t["task_id"] for t in document["tasks"]}
    if len(document["tasks"]) != SUITE_SIZE or len(ids) != SUITE_SIZE:
        parser.error(f"the source gave {len(document['tasks'])} tasks, not {SUITE_SIZE}. Nothing written.")
    Path(args.out).write_text(json.dumps(document, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {SUITE_SIZE} tasks to {args.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evals.webgames", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    fetch = sub.add_parser("fetch", help="build the page from the pinned source (free; no model key)")
    fetch.add_argument("--site", default="", help="the folder to build the page in")
    fetch.add_argument("--saved-file", default="", help="a saved copy of the source: used first, made after a download")
    fetch.add_argument("--source-only", action="store_true", help="only make --saved-file, no build")
    freeze = sub.add_parser("freeze", help="remake the fixed task list from upstream's task file (free)")
    freeze.add_argument("--source", required=True)
    freeze.add_argument("--out", default=str(TASKS_FILE))
    runp = sub.add_parser("run", help="run the puzzles through Operon (paid: agent model)")
    runp.add_argument("--site", default="", help="the folder 'fetch' built")
    runp.add_argument("--tasks-file", default=str(TASKS_FILE))
    runp.add_argument("--limit", type=whole_number, default=0)
    runp.add_argument("--only", default="", help="the task with this id, else every id that starts with it")
    runp.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    runp.add_argument("--task-timeout", type=seconds_above_0, default=TASK_TIMEOUT_S, help="seconds per task")
    runp.add_argument("--model", default="", help="registry model profile (" + ", ".join(MODEL_LABELS) + "); empty = Gemini")
    runp.add_argument("--gemini-model", default="", type=current_gemini_model, help="Gemini model for a run without --model (" + ", ".join(GEMINI_MODELS) + ")")
    runp.add_argument("--gemini-base-url", default="", type=m.checked_base_url,
                      help="Gemini endpoint for the task runs; empty = Google's. Plain http only for loopback")
    runp.add_argument("--max-cost-usd", type=usd, default=None,
                      help=f"stop starting tasks past this spend (default $MAX_RUN_COST_USD, else {DEFAULT_CAP_USD}; 0 = no cap)")
    add_task_cap_flag(runp)
    runp.add_argument("--operon-python", default=sys.executable)
    runp.add_argument("--out-dir", default=".var/bench")
    add_list_flag(runp)
    return parser


def main(argv: list[str] | None = None, *,
         run: Callable[..., subprocess.CompletedProcess] | None = None) -> int:
    """``run`` replaces the runner of ``operon run`` in tests."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "fetch":
        return cmd_fetch(args, parser)
    if args.cmd == "freeze":
        return cmd_freeze(args, parser)
    return cmd_run(args, parser, run or subprocess.run)


if __name__ == "__main__":
    sys.exit(main())
