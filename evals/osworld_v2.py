"""OSWorld 2.0 (release osworld-v2.1, KAN-497): Operon on OSWorld's own V2 tasks, scored by each task's evaluator.

    python -m evals.osworld_v2 --list
    HF_TOKEN=... python -m evals.osworld_v2 --fetch --osworld-repo DIR     # download and check; no model key needed
    GEMINI_API_KEY=... python -m evals.osworld_v2 --osworld-repo DIR --vm-image FILE --operon-python PY   # no HF_TOKEN
    python -m evals.osworld_v2 --demo --osworld-repo DIR --vm-image FILE --operon-python PY     # free: no key, no token
    python -m evals.osworld_v2 --cleanup     # delete the private folder and containers of the OSWorld image
    python -m evals.osworld_v2 --pins        # the code commit and VM image that scripts/osworld-vm/setup-v2.sh installs

The task files and assets are gated and secret, while this repo and its Actions logs are public. ``--fetch``, the only
command that uses ``HF_TOKEN``, downloads them into a private folder (0700) and checks them against the released hashes
and the task audit (``evals.osworld_v2_tasks``). The run is a second command, which refuses to start with ``HF_TOKEN``
set, checks the files again, deletes the folder when it ends and needs no Hugging Face. The run is two processes: the
**parent** starts a **child** (``--worker``) whose stdout and stderr go to a file in the private folder. Task code only ever runs in the child, which holds no key or token in its
environment: model keys arrive on stdin and are given only to the ``operon run`` subprocess. The parent prints and
writes only what it rebuilds through an allow-list: task numbers, scores, costs, step counts, seconds, fixed words and,
for an error, its exception type from a fixed list.

A demo that does not pass exits non-zero and prints its private log: the demo task and its data are ours and public.
``--max-task-cost-usd`` is checked while a task runs (operon is stopped and
the end state still scored); a task starts only if the run cap can cover it. It needs Python 3.12 with the
OSWorld-V2 checkout's dependencies, Docker, and Linux. It imports no ``operon``. Costs real credits and needs
Vickey's OK, except ``--demo``.
"""

from __future__ import annotations

import argparse
import ast
import builtins
import contextlib
import hashlib
import http.client
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
import warnings
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from evals import bench_runner
from evals import osworld_v2_tasks as tasks_tool
from evals.bench_runner import (
    COST_POLL_S,
    DEFAULT_GEMINI_MODEL,
    GEMINI_LABELS,
    GEMINI_MODELS,
    MODEL_LABELS,
    STOPPED_NOTE,
    BenchSpec,
    add_list_flag,
    add_run_flags,
    answered_suffix,
    check_model_flags,
    clean_fresh_look,
    clean_lost,
    clean_timing,
    clean_usage,
    cost_text,
    desktop_env,
    error_text,
    kill_until_gone,
    merge_usage,
    message_text,
    print_saved,
    read_model_id,
    run_cost,
    run_in_group,
    run_lost,
    run_prices,
    run_suite,
    run_usage,
    run_usage_gaps,
    shown_if_unsaved,
    write_atomically,
)
from evals.failure_cause import (
    _CAUSE_BY_STOP_REASON,
    judged_cause,
    no_score,
    no_score_line,
)
from evals.osworld_free import IMAGE

SUBSET_FILE = Path(__file__).with_name("osworld_v2_subset.json")
DEMO_TASK_FILE = Path(__file__).resolve().parent.parent / "evals/osworld_v2_demo_task.py"
DEMO_RECORDING = Path(__file__).with_name("osworld_v2_demo_recording.json")
DEMO_NUMBER = "000"  # no release task has this number
REPO_ROOT = Path(__file__).resolve().parent.parent
PRIVATE_NAME = ".operon-osworld-v2-private"
PASSWORD = "osworld-public-evaluation"
DOMAIN = "osworld_v2"
# The public VM image of the V2 dataset, at one commit. --pins hands these to setup-v2.sh.
IMAGE_URL = ("https://huggingface.co/datasets/xlangai/v2-image/resolve/6e16459a2feb5a8f1ed65babcfe7a2a6205d049d/"
             "osworld-v2-ubuntu-x86.qcow2.zip")
IMAGE_BYTES = 14_891_811_084
IMAGE_SHA256 = "14b08aa7ba6c023ecb91d46de8df5de32af4d1d6bd75ea925519caf9677fc8b3"
IMAGE_FILE = "osworld-v2-ubuntu-x86.qcow2"
MIN_FREE_GB = 60  # the zip, the unpacked image and the container's writable disk
MIN_RUN_FREE_GB = 16  # before every run: the assets (ASSET_LIMIT_BYTES at most) and 10 GB for a task's container
WORKER_FILE = "worker"  # which session the child leads, so --cleanup can stop it if the parent was killed
MANIFEST = "manifest.json"
WORK_FOLDERS = ("raw", "cache", "tmp", "cwd", "operon", "config")  # made new for every run
DEMO_LOG_LINES = 400
EVALUATE_SETTLE_S = 20.0
SPEC = BenchSpec(prog="osworld_v2", benchmark="osworld-v2.1-subset", title="OSWorld 2.0", environment="osworld",
                 url_var="OPERON_OSWORLD_URL", platform="linux", desktop_min_bytes=200_000,
                 hybrid=False, none_reset_is_error=False, client_password=PASSWORD)

# The only words the public report and the public lines may hold.
STATUSES = ("passed", "failed", "timed_out", "error", "cost_capped")
# RunFailureCause (tests/evals/test_osworld_v2.py keeps this in step with the enum; no operon import here).
CAUSES = ("max_steps", "cost_limit", "time_limit", "model_gave_up", "model_only_talked", "api_error", "environment_error", "model_blocked",
          "perception_failed", "run_crashed", "needs_user", "cancelled", "interrupted", "timeout", "bench_error",
          "wrong_result", "other")
RUN_STATUSES = ("pending", "running", "waiting_for_user", "succeeded", "failed", "cancelled")
STOP_REASONS = (*_CAUSE_BY_STOP_REASON, "task_completed")
STAGES = ("starting", "loading", "running", "finished")
MODEL_KEYS = ("GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY")
# The child's environment is this allow-list only, so no key, token or runner setting reaches task code.
CHILD_ENV_ALLOW = (
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "XDG_RUNTIME_DIR",
    "DOCKER_HOST", "DOCKER_CONFIG", "DOCKER_CERT_PATH", "DOCKER_TLS_VERIFY", "SSL_CERT_FILE", "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE", "LD_LIBRARY_PATH", "VIRTUAL_ENV",
)
_NUMBER_RE = re.compile(r"[0-9]{3}")
_FOLDER_RE = re.compile(r"[A-Za-z0-9_-]+")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
ASSET_LIMIT_BYTES = 6_000_000_000  # all files at ASSETS_COMMIT together are 4.9 GB


class SetupTimeout(RuntimeError):
    pass


class EvaluateTimeout(RuntimeError):
    pass


class BadScore(ValueError):
    pass


# The exception names the public report may hold. Any other is "other": task code could name one after its content.
ERROR_TYPES = frozenset(
    {name for name, value in vars(builtins).items() if isinstance(value, type) and issubclass(value, BaseException)}
    | {c.__name__ for c in (SetupTimeout, EvaluateTimeout, BadScore)}
    | {"TimeoutExpired", "CalledProcessError", "JSONDecodeError", "HTTPError", "ConnectTimeout", "ReadTimeout",
       "ReadError", "ConnectError", "APIError", "ImageNotFound", "NotFound", "DockerException"}
    # OSWorld's own public class names.
    | {"EnvironmentSetupError", "EvaluationInfrastructureError", "PortAllocationError"})


# Every value of a public row's "error": what _error_word returns, and the two words set outside it.
ERROR_WORDS = ("setup timed out", "evaluate timed out", "bad score", "setup error", "operon error", "evaluate error",
               "error", "run ended early")


class _Alarm(BaseException):
    """Not an ``Exception``, so OSWorld's own retry loops cannot swallow a time limit."""


class StopAsked:
    """The signal handler of a run. The first signal raises ``KeyboardInterrupt``; a later one never does, so it cannot
    break the clean-up. Python drops an exception raised while it runs a weakref callback or a ``__del__``, so the
    signal is also remembered, and every wait calls ``check`` to raise what was dropped (KAN-649)."""

    def __init__(self) -> None:
        self.asked = False

    def handle(self, *_: Any) -> None:
        if not self.asked:
            self.asked = True
            raise KeyboardInterrupt

    def check(self) -> None:
        if self.asked:
            raise KeyboardInterrupt


@contextlib.contextmanager
def time_limit(seconds: float, error: type[Exception]) -> Iterator[None]:
    """Raise ``error`` when the block takes longer than ``seconds``. Main thread, POSIX; no limit elsewhere."""
    if sys.platform == "win32" or seconds <= 0:
        yield
        return

    def fire(*_: Any) -> None:
        raise _Alarm

    previous = signal.signal(signal.SIGALRM, fire)
    signal.setitimer(signal.ITIMER_REAL, seconds, 5.0)  # repeats, in case something swallows the first
    try:
        yield
    except _Alarm:
        raise error(f"took longer than {seconds:.0f}s") from None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def read_score(result: Any) -> float:
    """The score of ``env.evaluate()``: a number, or a dict with "score". Anything odd is an error, never a pass."""
    value = result.get("score") if isinstance(result, dict) else result
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise BadScore("the evaluator gave no score between 0 and 1")
    return float(value)


# --- the child: DesktopEnv, the cost-capped operon run -----------------------------------------------


def make_env(vm_image: str, cache_dir: str, task: Any) -> Any:
    from desktop_env.desktop_env import DesktopEnv

    return DesktopEnv(provider_name="docker", path_to_vm=vm_image, action_space="pyautogui",
                      screen_size=(1920, 1080), headless=True, os_type="Ubuntu", require_a11y_tree=False,
                      client_password=PASSWORD, cache_dir=cache_dir, volume_size=task.get("volume_size"))


def _docker(*args: str) -> str | None:
    """The output of one docker command, or None when there is no docker or it failed."""
    docker = shutil.which("docker")
    if docker is None:
        return None
    try:
        done = subprocess.run([docker, *args], capture_output=True, text=True, timeout=120, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def image_volumes() -> list[str]:
    """The volumes of the containers made from the OSWorld image. OSWorld-V2 removes a container without them."""
    ids = (_docker("ps", "-aq", "--filter", f"ancestor={IMAGE}") or "").split()
    if not ids:
        return []
    names = _docker("inspect", "--format", '{{range .Mounts}}{{if eq .Type "volume"}}{{println .Name}}{{end}}{{end}}',
                    *ids)
    return (names or "").split()


def volume_names(*filters: str) -> set[str] | None:
    """The names docker lists, or None when they could not be read."""
    listed = _docker("volume", "ls", "-q", *filters)
    return None if listed is None else set(listed.split())


def new_anonymous_volumes(before: set[str] | None) -> list[str]:
    """The unused volumes made since ``before`` whose name docker made up (64 hex characters). OSWorld removes a
    container without its volumes after a failed start and on each setup retry. None before: none can be told."""
    if before is None:
        return []
    unused = volume_names("--filter", "dangling=true") or set()
    return [name for name in unused - before if _SHA256_RE.fullmatch(name)]


def remove_containers() -> int | None:
    """Remove the containers made from the OSWorld image, with their anonymous volumes, and no other container.
    How many there were, or None when they could not all be removed."""
    listed = _docker("ps", "-aq", "--filter", f"ancestor={IMAGE}")
    if listed is None:
        return None
    ids = listed.split()
    if ids and _docker("rm", "-f", "-v", *ids) is None:
        return None
    return len(ids)


class TaskEnv:
    """One fresh ``DesktopEnv`` (a new container) per task, with time limits on setup and evaluation."""

    def __init__(self, factory: Callable[[Any], Any], setup_timeout: float, evaluate_timeout: float) -> None:
        self._factory, self._setup_timeout, self._evaluate_timeout = factory, setup_timeout, evaluate_timeout
        self._env: Any = None
        self._open = False  # a desktop may exist, made or half made
        self._volumes_before: set[str] | None = None

    @property
    def vm_ip(self) -> str:
        return self._env.vm_ip

    @property
    def server_port(self) -> int:
        return self._env.server_port

    def reset(self, task_config: Any) -> Any:
        self.close()
        self._volumes_before, self._open = volume_names(), True
        try:
            with time_limit(self._setup_timeout, SetupTimeout):  # the desktop boots in the factory
                self._env = self._factory(task_config)
                return self._env.reset(task_config=task_config)
        finally:
            if self._env is None:  # the factory failed: no object to close, but its container may still run
                self.close()

    def evaluate(self) -> float:
        with time_limit(self._evaluate_timeout, EvaluateTimeout):
            return read_score(self._env.evaluate())

    def close(self) -> None:
        if not self._open:
            return
        self._open = False
        env, self._env = self._env, None
        volumes = image_volumes()  # asked while the container is still there
        if env is None:
            if remove_containers() is None:
                print("the containers of the OSWorld image could not all be removed")
        else:
            try:
                env.close()
            except Exception as exc:  # private log; a stuck container must not lose the scores
                print(f"could not close the desktop: {error_text(exc, sys.maxsize)}")
        volumes = sorted({*volumes, *new_anonymous_volumes(self._volumes_before)})  # asked once the containers went
        if volumes:
            _docker("volume", "rm", *volumes)  # these names only, never a prune


def task_spend(runs_root: Path) -> float:
    """USD of every run folder of one task."""
    if not runs_root.is_dir():
        return 0.0
    return sum(run_cost(p.name, runs_root) for p in runs_root.iterdir() if p.is_dir())


def _start_time(pid: int) -> str | None:
    """When the process started, in clock ticks since boot; None when there is no such process."""
    try:
        return Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace").rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def _boot_id() -> str:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def record_worker(private: Path, pid: int) -> None:
    record = {"session": pid, "start": _start_time(pid), "boot": _boot_id()}
    (private / WORKER_FILE).write_text(json.dumps(record), encoding="utf-8")


def kill_recorded_worker(private: Path) -> None:
    """Stop what is left of an earlier run's child session. Nothing is killed after a reboot, or when another process
    now has the child's id. While any member of a session lives, Linux does not give its id to a new process."""
    if private.is_symlink():
        return
    try:
        record = json.loads((private / WORKER_FILE).read_text(encoding="utf-8"))
        session, start, boot = int(record["session"]), record["start"], record["boot"]
    except (OSError, ValueError, KeyError, TypeError):
        return
    if session <= 1 or boot != _boot_id() or _start_time(session) not in (None, start):
        return
    kill_until_gone(3, session)


def capped_run(runs_root: Path, cap_usd: float, poll_s: float, capped: list[bool], demo_recording: str = "",
               operon_python: str = "",
               check_stop: Callable[[], None] = lambda: None) -> Callable[..., subprocess.CompletedProcess]:
    """A ``subprocess.run`` for ``bench_runner.run_one`` that stops operon at the task's cost cap or time limit,
    with its whole process group. ``demo_recording`` replaces the model by a free replay of that recording.
    ``check_stop`` raises when a stop was asked for; it is called before operon starts, at every poll and when
    operon has ended."""

    def run(cmd: list[str], *, env: dict[str, str] | None = None, timeout: float | None = None,
            **_: Any) -> subprocess.CompletedProcess:
        if demo_recording:
            cmd = [operon_python, "-m", "evals.replay", "play", demo_recording, "--osworld-url",
                   (env or {})[SPEC.url_var], "--json"]
        def over() -> bool:
            check_stop()
            if task_spend(runs_root) + (task_lost(runs_root).get("lost_call_max_usd") or 0.0) < cap_usd:
                return False
            capped.append(True)
            return True

        check_stop()  # a stop lost during the task's setup must not start a paid operon
        done = run_in_group(cmd, env=env, timeout=timeout, stop_when=over, poll_s=poll_s)
        check_stop()  # a stop kills operon first, which ends the wait before the next poll
        return done

    return run


def task_lost(runs_root: Path) -> dict[str, Any]:
    """The lost calls of every run folder of one task (``bench_runner.run_lost``)."""
    if not runs_root.is_dir():
        return {}
    return run_lost(runs_root, *sorted(p.name for p in runs_root.iterdir() if p.is_dir()))


def task_usage(runs_root: Path) -> dict[str, Any] | None:
    """The usage of every run folder of one task (KAN-521), as ``task_spend`` sums their cost."""
    return merge_usage([run_usage(p.name, runs_root) for p in runs_root.iterdir() if p.is_dir()])


def count_steps(runs_root: Path) -> int:
    return sum(1 for p in runs_root.glob("*/step_*") if p.is_dir())


def run_task(env: TaskEnv, task: dict[str, str], cfg: dict[str, Any], keys: dict[str, str],
             load: Callable[[str], Any], *, runs_root: str, logs_dir: str,
             check_stop: Callable[[], None] = lambda: None) -> dict[str, Any]:
    number = task["id"]
    task_runs = Path(runs_root) / number
    task_runs.mkdir(parents=True, exist_ok=True)
    with time_limit(cfg["setup_timeout"], SetupTimeout):
        config = load(str(Path(cfg["tasks_dir"]) / f"task_{number}.py"))
    capped: list[bool] = []
    replayed: list[str] = []
    runner = capped_run(task_runs, cfg["max_task_cost_usd"], cfg["cost_poll_s"], capped,
                        cfg["demo_recording"], cfg["operon_python"], check_stop)

    def run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        done = runner(cmd, **kwargs)
        replayed.append(done.stdout)
        return done

    def task_env(url: str) -> dict[str, str]:
        return {**desktop_env(SPEC, url, str(task_runs), cfg["model"], cfg["done_check"] == "on",
                              cfg["gemini_model"]), **keys}

    result = bench_runner.run_one(
        SPEC, env, {**task, "instruction": str(config["instruction"])}, config,
        url=lambda: f"http://{env.vm_ip}:{env.server_port}", task_env=task_env, max_steps=cfg["max_steps"],
        timeout_s=cfg["task_timeout"], python=cfg["operon_python"], runs_root=str(task_runs),
        settle_s=cfg["settle_s"], logs_dir=logs_dir, run=run, needs_state=not cfg["demo_recording"],
        we_stopped=lambda: bool(capped))
    result["cost_usd"] = round(task_spend(task_runs), 4)
    result["usage"] = task_usage(task_runs)
    result.update(task_lost(task_runs))
    folders = sorted(p.name for p in task_runs.iterdir() if p.is_dir())
    if timing := result.get("timing"):  # calls and steps over every run folder, as the spend
        timing.update(bench_runner.call_counts(task_runs, folders))
        if timing["error_at"]:
            timing["error_step"] = bench_runner.last_step(task_runs, folders)
    result["steps"] = count_steps(task_runs) or _replayed_steps(replayed)
    for folder in task_runs.iterdir():
        if folder.is_dir() and folder.name != result["run_id"]:
            for name, count in run_usage_gaps(folder.name, task_runs).items():
                result[name] += count
    if capped and result["status"] != "error":
        result["status"] = "cost_capped"
    return result


def _replayed_steps(outputs: list[str]) -> int:
    """The demo's step count, from ``evals.replay play --json``."""
    for line in reversed("".join(outputs).splitlines()):
        if line.startswith("{"):
            with contextlib.suppress(ValueError, AttributeError, TypeError):
                return int(json.loads(line).get("matched_steps") or 0)
    return 0


def worker() -> int:
    """The child. Everything it prints goes to the private log."""
    job = json.load(sys.stdin)
    with open(os.devnull, "rb") as null:
        os.dup2(null.fileno(), 0)  # task code must not be able to read the keys again

    stop = StopAsked()
    signal.signal(signal.SIGTERM, stop.handle)
    cfg, keys = job["config"], job["keys"]
    private = Path(cfg["private"])
    stage = private / "stage"
    stage.write_text("loading", encoding="utf-8")
    repo = Path(cfg["osworld_repo"])
    sys.path.insert(0, str(repo))
    from task_loader import load_task_from_file

    args = argparse.Namespace(**cfg["args"])
    tasks = [{"domain": DOMAIN, "id": n, "instruction": ""} for n in job["tasks"]]
    probe = {**desktop_env(SPEC, "http://127.0.0.1", None, args.model, args.done_check == "on", args.gemini_model),
             **keys}
    model_id = None if cfg["demo_recording"] else read_model_id(args, probe, subprocess.run, "OSWorld 2.0 model id")
    stage.write_text("running", encoding="utf-8")

    def task_env(task_config: Any) -> Any:
        return make_env(cfg["vm_image"], str(private / "cache"), task_config)

    def stop_before(_task: dict[str, str]) -> bool:
        stop.check()
        return False

    code = run_suite(
        SPEC, args, tasks, suite_size=job["suite_size"], model_id=model_id,
        env_factory=lambda: TaskEnv(task_env, cfg["setup_timeout"], cfg["evaluate_timeout"]),
        run_task=lambda env, task, **dirs: run_task(env, task, cfg, keys, load_task_from_file,
                                                check_stop=stop.check, **dirs),
        stop_before=stop_before,
        reserve_usd=cfg["max_task_cost_usd"],
        charge_cut_offs=not cfg["demo_recording"])  # the demo replays a recording: there is no model call to lose
    stage.write_text("finished", encoding="utf-8")
    return code


# --- the parent: downloads ---------------------------------------------------------------------------


def load_subset(path: Path = SUBSET_FILE) -> list[dict[str, str]]:
    """The fixed task list; refuses anything but plain numbers and sha256 values of this release."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("release") != tasks_tool.RELEASE:
        raise tasks_tool.Stopped("the task list is for another release")
    seen: set[str] = set()
    for task in data["tasks"]:
        number, sha = str(task["number"]), str(task["sha256"])
        if not _NUMBER_RE.fullmatch(number) or not _SHA256_RE.fullmatch(sha) or number in seen or number == DEMO_NUMBER:
            raise tasks_tool.Stopped("the task list has a bad or repeated entry")
        seen.add(number)
    return data["tasks"]


def _asset_names(source: bytes) -> set[str]:
    """The paths a task file writes out in ``asset("...")``."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if (isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", "")) == "asset"
                and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
            found.add(node.args[0].value.lstrip("/"))
    return found


def _inside(folder: str, path: str) -> bool:
    parts = path.split("/")
    return (path.startswith(folder + "/") and "\\" not in path and "\x00" not in path
            and not any(p in ("", ".", "..") for p in parts))


def _tree(hub: tasks_tool.Hub, folder: str, number: str) -> list[dict[str, Any]]:
    """The files of one folder of the assets dataset; [] when it has none. The folder name can come from a gated task
    file, so a message names the task ``number`` that uses it, never the folder."""
    url = f"{tasks_tool.HUB}/api/datasets/{tasks_tool.ASSETS_REPO}/tree/{tasks_tool.ASSETS_COMMIT}/{folder}?recursive=true"
    files: list[dict[str, Any]] = []
    for _page in range(tasks_tool.MAX_TREE_PAGES):
        status, body, link = hub.get(url, tasks_tool.MAX_PAGE_BYTES)
        if status == 404 and not files:
            return []
        if status != 200 or len(body) > tasks_tool.MAX_PAGE_BYTES:
            raise tasks_tool.Stopped(f"an asset list of task {number} could not be read (status {status})")
        entries = json.loads(body)
        files += [entry for entry in entries if entry.get("type") == "file"]
        found = re.search(r'<([^<>]*)>\s*;\s*rel="next"', link)
        if not found:
            return files
        url = found.group(1)
        parts = urlsplit(url)
        if parts.scheme != "https" or parts.netloc != urlsplit(tasks_tool.HUB).netloc:
            break
    raise tasks_tool.Stopped(f"an asset list of task {number} could not be read to the end")


def _download(opener: Any, token: str, url: str, target: Path, entry: dict[str, Any],
              sleep: Callable[[float], None], check_stop: Callable[[], None] = lambda: None) -> bool:
    """Stream one asset to ``target`` and check the size and hash the tree gave. False after the last try."""
    lfs = entry.get("lfs") or {}
    size = lfs.get("size", entry.get("size"))
    for attempt in range(tasks_tool.TRIES):
        if attempt:
            sleep(2.0**attempt)
        request = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
        sha256 = hashlib.sha256()
        blob = hashlib.sha1(f"blob {size}\0".encode(), usedforsecurity=False)
        done = 0
        try:
            with opener.open(request, timeout=tasks_tool.TIMEOUT_S) as response, target.open("wb") as out:
                while chunk := response.read(1 << 20):
                    check_stop()
                    done += len(chunk)
                    if done > (size if isinstance(size, int) else ASSET_LIMIT_BYTES):
                        break
                    sha256.update(chunk)
                    blob.update(chunk)
                    out.write(chunk)
        except urllib.error.HTTPError as exc:
            exc.close()
            if exc.code != 429 and exc.code < 500:
                return False
            continue
        except (OSError, http.client.HTTPException):
            continue
        if isinstance(size, int) and done != size:
            continue
        if lfs.get("oid"):
            if sha256.hexdigest() != str(lfs["oid"]).removeprefix("sha256:"):
                continue
        elif entry.get("oid") and isinstance(size, int) and blob.hexdigest() != entry["oid"]:
            continue
        return True
    return False


def _released_hashes(repo: Path) -> dict[str, Any]:
    raw = (repo / "benchmark_releases" / f"{tasks_tool.RELEASE}.task_hashes.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != tasks_tool.HASHES_SHA256:
        raise tasks_tool.Stopped("the hash list in the checkout is not the released one")
    return json.loads(raw)["files"]


def fetch_tasks(repo: Path, subset: list[dict[str, str]], numbers: list[str], private: Path, hub: tasks_tool.Hub,
                opener: Any, token: str, sleep: Callable[[float], None],
                check_stop: Callable[[], None] = lambda: None) -> None:
    """Download the chosen tasks and their assets into ``private``; every message holds only numbers. ``check_stop``
    raises when a stop was asked for; it is called before every task and asset file."""
    hashes = _released_hashes(repo)
    index = tasks_tool.Index(repo)
    pinned = {t["number"]: t["sha256"] for t in subset}
    wanted: dict[str, list[str]] = {}  # folder -> the task numbers that use it
    named: dict[str, set[str]] = {}
    for number in numbers:
        check_stop()
        name = f"task_{number}.py"
        expected = hashes.get(name)
        if not expected or expected["sha256"] != pinned[number]:
            raise tasks_tool.Stopped(f"task {number} is not the one in the released hash list")
        url = tasks_tool._resolve_url(tasks_tool.TASKS_REPO, tasks_tool.TASKS_COMMIT, name)
        status, body, _link = hub.get(url, int(expected["size"]))
        if status != 200:
            raise tasks_tool.Stopped(f"task {number} could not be downloaded (status {status})")
        if hashlib.sha256(body).hexdigest() != pinned[number]:
            raise tasks_tool.Stopped(f"task {number} does not match the released hash")
        if tasks_tool.classify(body, index)[0]:
            raise tasks_tool.Stopped(f"task {number} is not one the task check finds runnable")
        (private / "tasks" / name).write_bytes(body)
        named[number] = _asset_names(body)
        folders = {f"task_{number}"} | {path.split("/")[0] for path in named[number] if "/" in path}
        for folder in folders:
            if not _FOLDER_RE.fullmatch(folder):
                raise tasks_tool.Stopped(f"task {number} names an asset in an unexpected place")
            wanted.setdefault(folder, []).append(number)
    assets = private / "assets"
    total = 0
    for folder, users in sorted(wanted.items()):
        for entry in _tree(hub, folder, users[0]):
            check_stop()
            path = str(entry.get("path", ""))
            total += int(entry.get("size") or 0)
            if not _inside(folder, path) or total > ASSET_LIMIT_BYTES:
                raise tasks_tool.Stopped(f"task {users[0]} has an asset list that is refused")
            target = assets / path
            target.parent.mkdir(parents=True, exist_ok=True)
            url = tasks_tool._resolve_url(tasks_tool.ASSETS_REPO, tasks_tool.ASSETS_COMMIT, path)
            if not _download(opener, token, url, target, entry, sleep, check_stop):
                raise tasks_tool.Stopped(f"task {users[0]}: an asset could not be downloaded and checked")
    for number, paths in named.items():
        if not all((assets / p).exists() or (assets / unquote(p)).exists() for p in paths):
            raise tasks_tool.Stopped(f"task {number} names an asset the dataset does not have")


# --- the parent: the private folder, the child, the public report ------------------------------------


def make_private(base: Path) -> Path:
    """A new, empty 0700 folder under ``base``; leftovers of an earlier run are deleted first."""
    private = base.resolve() / PRIVATE_NAME
    remove_private(private)
    private.mkdir(parents=True, mode=0o700)
    private.chmod(0o700)
    for name in ("tasks", "assets", *WORK_FOLDERS):
        (private / name).mkdir(mode=0o700)
    return private


def private_path(work_dir: str) -> Path:
    return (Path(work_dir).expanduser() if work_dir else Path.home()).resolve() / PRIVATE_NAME


def _file_hashes(assets: Path) -> dict[str, str]:
    """The sha256 of every downloaded asset, by its path under ``assets``. A link or other odd entry is refused."""
    found: dict[str, str] = {}
    for path in sorted(assets.rglob("*")):
        if path.is_dir() and not path.is_symlink():
            continue
        if path.is_symlink() or not path.is_file():
            raise tasks_tool.Stopped("the fetched files are not as they were downloaded")
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            while chunk := handle.read(1 << 20):
                digest.update(chunk)
        found[path.relative_to(assets).as_posix()] = digest.hexdigest()
    return found


def write_manifest(private: Path, numbers: list[str]) -> None:
    data = {"release": tasks_tool.RELEASE, "numbers": numbers, "assets": _file_hashes(private / "assets")}
    (private / MANIFEST).write_text(json.dumps(data), encoding="utf-8")


def open_fetched(repo: Path, subset: list[dict[str, str]], numbers: list[str], private: Path) -> None:
    """Check the folder ``--fetch`` left, and every file in it again, then make the work folders new. The task files
    are checked against the pinned and released hashes; the assets against the hashes noted when they were checked."""
    if private.is_symlink() or not private.is_dir():
        raise tasks_tool.Stopped("there are no fetched task files; run --fetch first")
    if sys.platform != "win32":
        info = private.stat()
        if info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise tasks_tool.Stopped("the private folder is not ours alone")
    try:
        manifest = json.loads((private / MANIFEST).read_text(encoding="utf-8"))
        fetched = set(manifest["numbers"])
        assets = dict(manifest["assets"])
    except (OSError, ValueError, KeyError, TypeError):
        raise tasks_tool.Stopped("the fetch did not finish; run --fetch again") from None
    hashes = _released_hashes(repo)
    index = tasks_tool.Index(repo)
    pinned = {t["number"]: t["sha256"] for t in subset}
    for number in numbers:
        path = private / "tasks" / f"task_{number}.py"
        if number not in fetched or path.is_symlink() or not path.is_file():
            raise tasks_tool.Stopped(f"task {number} was not fetched")
        body = path.read_bytes()
        expected = hashes.get(path.name) or {}
        if not pinned[number] == expected.get("sha256") == hashlib.sha256(body).hexdigest():
            raise tasks_tool.Stopped(f"task {number} does not match the released hash")
        if tasks_tool.classify(body, index)[0]:
            raise tasks_tool.Stopped(f"task {number} is not one the task check finds runnable")
    if manifest.get("release") != tasks_tool.RELEASE or _file_hashes(private / "assets") != assets:
        raise tasks_tool.Stopped("the fetched files are not as they were downloaded")
    for name in WORK_FOLDERS:
        remove_private(private / name)
        (private / name).mkdir(mode=0o700)
    for name in ("stage", "child.log", WORKER_FILE):
        remove_private(private / name)


def remove_private(private: Path) -> None:
    if private.is_symlink() or private.is_file():
        private.unlink()
    elif private.exists():
        shutil.rmtree(private)


def child_env(private: Path) -> dict[str, str]:
    env = {k: os.environ[k] for k in CHILD_ENV_ALLOW if k in os.environ}
    paths = [str(REPO_ROOT)] + [os.path.abspath(p) for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    env.update({
        "PYTHONPATH": os.pathsep.join(paths),
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "TMPDIR": str(private / "tmp"),
        "OSWORLD_FILE_BASE_URL": str(private / "assets"),
        # Operon's own memory, settings and artifacts hold the task text: all inside the private folder.
        "OPERON_RUNTIME_ROOT": str(private / "operon"),
        "OPERON_CONFIG_DIR": str(private / "config"),
    })
    return env


def kill_session(proc: subprocess.Popen, grace_s: float = 60.0) -> None:
    """Stop the child and everything left in its session: first asked nicely, so it can stop operon and the desktop."""
    if proc.poll() is None:
        proc.terminate()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(grace_s)
    if sys.platform != "win32":
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
        kill_until_gone(3, proc.pid)
    proc.kill()
    proc.wait()


def _number(value: Any, *, high: float = 1e12) -> float:
    """A finite number from 0 to ``high``, else 0."""
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and 0 <= value <= high
    return value if ok else 0


def _word(value: Any, allowed: tuple[str, ...], other: str | None = None) -> str | None:
    if value is None:
        return None
    return value if isinstance(value, str) and value in allowed else other


def _error_word(row: dict[str, Any]) -> str:
    error, note = str(row.get("error") or ""), str(row.get("note") or "")
    for start, word in (("SetupTimeout:", "setup timed out"), ("EvaluateTimeout:", "evaluate timed out"),
                        ("BadScore:", "bad score")):
        if error.startswith(start):
            return word
    for phase in ("setup", "reset", "operon", "evaluate"):
        if note.startswith(f"{phase} error:"):
            return "setup error" if phase == "reset" else f"{phase} error"
    return "error"


def _error_type(row: dict[str, Any]) -> str | None:
    """The exception's type name from the raw "TypeName: message"; None when the row has no error."""
    name = str(row.get("error") or "").split(":", 1)[0]
    return (name if name in ERROR_TYPES else "other") if name else None


def public_row(row: Any, numbers: list[str]) -> dict[str, Any] | None:
    """One result rebuilt from the allow-list; None when it is not one of our tasks. A public row stays the same."""
    if not isinstance(row, dict) or row.get("id") not in numbers:
        return None
    status = _word(row.get("status"), STATUSES, "error") or "error"
    raw_score = row.get("score")
    score = float(_number(raw_score, high=1))
    bad = score != raw_score
    if bad:
        status = "error"
    if status == "error":
        score = 0.0
    passed = score >= 1.0 and status != "error"
    error = error_type = None
    if status == "error":
        if bad:
            error = "bad score"
        elif "error_type" in row and row.get("error") in ERROR_WORDS:  # already public (the dashboard's second pass)
            error = row["error"]
            error_type = _word(row["error_type"], (*ERROR_TYPES, "other"), "other")
        else:
            error, error_type = _error_word(row), _error_type(row)
    # The public row drops the run's failure detail (it may hold task text), so the cause is judged while it is here.
    cause, detail = row.get("failure_cause"), row.get("error")
    if isinstance(cause, str):
        cause = judged_cause(cause, detail if isinstance(detail, str) else None)
    safe = {
        "domain": DOMAIN, "id": numbers[numbers.index(row["id"])], "score": score, "passed": passed, "status": status,
        "cost_usd": round(float(_number(row.get("cost_usd"))), 4), "seconds": int(_number(row.get("seconds"))),
        "steps": int(_number(row.get("steps"))),
        "steps_without_usage": int(_number(row.get("steps_without_usage"))),
        "unreadable_usage_files": int(_number(row.get("unreadable_usage_files"))),
        "run_status": _word(row.get("run_status"), RUN_STATUSES),
        "stop_reason": _word(row.get("stop_reason"), STOP_REASONS),
        "failure_cause": None if passed else _word(cause, CAUSES, "other"),
        "error": error,
        "error_type": error_type,
    }
    if row.get("cut_off") is True:  # KAN-521: never finished, so in neither side of a rate
        safe["cut_off"] = True
    if "usage" in row:  # KAN-521: known keys, numbers, plain model ids and fixed kinds only
        safe["usage"] = clean_usage(row["usage"])
    safe.update(clean_lost(row))
    if timing := clean_timing(row.get("timing")):  # KAN-544: times and numbers only
        safe["timing"] = timing
    if fresh_look := clean_fresh_look(row.get("fresh_look")):  # KAN-537: counts and times only
        safe["fresh_look"] = fresh_look
    return safe


def read_raw(private: Path) -> dict[str, Any]:
    """The child's raw report, or {} when there is none yet or it is half written."""
    for path in sorted((private / "raw").glob(f"{SPEC.prog}-*.json")):
        with contextlib.suppress(OSError, ValueError):
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("results"), list):
                return data
    return {}


def _started_of(private: Path, number: str) -> float | None:
    """When the running task began, from the note ``bench_runner.record_stopped_task`` leaves; None if unknown."""
    try:
        note = json.loads((private / "raw" / f"{SPEC.prog}-runs" / STOPPED_NOTE).read_text(encoding="utf-8"))
        return float(note["started"]) if note["row"]["id"] == number else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def unfinished_rows(private: Path, numbers: list[str], done: list[dict[str, Any]],
                    ended: float | None = None) -> list[dict[str, Any]]:
    """Tasks that started but have no result: their spend still counts. ``ended`` is when the run was over, None
    while it still goes on."""
    rows = []
    finished = {r["id"] for r in done}
    for number in numbers:
        root = private / "raw" / f"{SPEC.prog}-runs" / number
        if number in finished or not root.is_dir():
            continue
        gaps = [run_usage_gaps(p.name, root) for p in root.iterdir() if p.is_dir()]
        row = public_row({"id": number, "status": "error", "score": 0.0, "cost_usd": task_spend(root),
                          "usage": task_usage(root), **task_lost(root),
                          "steps": count_steps(root), "failure_cause": "bench_error", "cut_off": True,
                          **{k: sum(g[k] for g in gaps) for k in (gaps[0] if gaps else {})}}, numbers)
        assert row is not None
        folders = sorted(p.name for p in root.iterdir() if p.is_dir())
        timing = bench_runner.task_timing(root, folders, started=_started_of(private, number), finished=ended,
                                          error_at=ended)
        if ended is None:
            timing["finished_at"] = None
        rows.append({**row, "error": "run ended early", "error_type": None, "timing": timing})
    return rows


def result_line(report: dict[str, Any], target: Path) -> str:
    """The last line a run prints."""
    total = report["summary"]
    mean = "none" if total["mean_score"] is None else f"{total['mean_score']:.3f}"
    cost = bench_runner.total_cost_text(report["results"], total["cost_usd"], 3)
    return f"{total['passed']}/{total['tasks']} passed, mean score {mean}, {cost}, report: {target}"


def public_report(raw: dict[str, Any], rows: list[dict[str, Any]], args: argparse.Namespace, *, planned: int,
                  suite_size: int, complete: bool, started_at: str,
                  finished_at: str | None = None) -> dict[str, Any]:
    stop = raw.get("budget_stop")
    model_id = raw.get("model_id")
    if model_id not in GEMINI_MODELS:
        # No raw report yet, or an unknown value: a Gemini run still names the model it sets (KAN-510).
        model_id = None if args.demo or args.model else args.gemini_model or DEFAULT_GEMINI_MODEL
    name = "Demo" if args.demo else MODEL_LABELS.get(args.model) or GEMINI_LABELS.get(args.gemini_model or DEFAULT_GEMINI_MODEL, "Gemini")
    done_check = args.done_check == "on"
    summary = bench_runner.summarize(rows)
    finished = [r for r in rows if not r.get("cut_off")]  # as summarize: a cut-off task is in no mean
    n = len(finished)
    empty = None if rows else 0.0
    summary["mean_score"] = round(sum(r["score"] for r in finished) / n, 3) if n else empty
    summary["cost_capped"] = sum(r["status"] == "cost_capped" for r in finished)
    summary["mean_steps"] = round(sum(r["steps"] for r in finished) / n, 1) if n else empty
    return {
        # A demo is not a result of the benchmark, so it does not carry the benchmark's name.
        "benchmark": "osworld-v2.1-demo" if args.demo else SPEC.benchmark, "harness": "thin", "auto_confirm": True,
        "started_at": started_at, "finished_at": finished_at, "git_sha": bench_runner.checkout_commit(),
        "version": bench_runner.checkout_version(), "model": args.model,
        "model_id": model_id, "done_check": done_check,
        "fresh_look": bench_runner.SHARED_SETTINGS["OPERON_FRESH_LOOK"],
        "max_steps": args.max_steps, "max_task_cost_usd": args.max_task_cost_usd,
        "password_line": not args.demo and bool(SPEC.client_password),  # a demo asks no model
        "label": f"{name} · {SPEC.title}" + (" · done check" if done_check else "") + answered_suffix(summary),
        "summary": summary, "results": rows,
        "prices": run_prices(rows, started_at),
        "tasks_planned": planned, "suite_size": suite_size, "complete": complete,
        "budget_stop": {"limit_usd": _number(stop.get("limit_usd")), "spent_usd": _number(stop.get("spent_usd")),
                        "tasks_run": int(_number(stop.get("tasks_run"))), "tasks_planned": planned,
                        **({"lost_call_max_usd": float(_number(stop.get("lost_call_max_usd"))),
                            "lost_calls": int(_number(stop.get("lost_calls")))} if "lost_call_max_usd" in stop else {})}
        if isinstance(stop, dict) else None,
    }


class PublicReport:
    """The one public report file of a run. It is rewritten (atomically) while the run goes on, with ``complete``
    false, so a cancelled job still holds the finished scores and the spend, the running task's included."""

    def __init__(self, out: Path, private: Path, args: argparse.Namespace, numbers: list[str], suite_size: int,
                 started_at: str) -> None:
        self.target = out / f"{SPEC.prog}-{time.strftime('%Y%m%dT%H%M%S')}.json"
        self._private, self._args, self._numbers = private, args, numbers
        self._suite_size, self._started_at = suite_size, started_at
        self._raw: dict[str, Any] = {}
        self._saved: tuple[Any, ...] | None = None

    def save(self, *, finished: bool = False, code: int = -1) -> dict[str, Any]:
        self._raw = read_raw(self._private) or self._raw  # the child may be half way through writing it
        rows = [safe for row in self._raw.get("results", []) if (safe := public_row(row, self._numbers))]
        rows += unfinished_rows(self._private, self._numbers, rows, ended=time.time() if finished else None)
        state = (rows, self._raw.get("budget_stop"))
        if not finished and (not rows or state == self._saved):
            return {}
        complete = finished and code == 0 and self._raw.get("complete") is True
        report = public_report(self._raw, rows, self._args, planned=len(self._numbers), suite_size=self._suite_size,
                               complete=complete, started_at=self._started_at,
                               finished_at=bench_runner.utc_text() if finished else None)
        # KAN-685: the last save is the only one whose rows are printed if it fails; a poll is tried again.
        said = (shown_if_unsaved(lambda: print_saved(report["results"], report["summary"])) if finished
                else contextlib.nullcontext())
        with said:
            self.target.parent.mkdir(parents=True, exist_ok=True)
            write_atomically(self.target, json.dumps(report, indent=1) + "\n")
        self._saved = state
        return report


def task_line(row: dict[str, Any]) -> str:
    error = f" ({', '.join(filter(None, (row['error'], row['error_type'])))})" if row["status"] == "error" else ""
    return (f"task {row['id']}: {row['status']}{error}, score {row['score']:.2f}, {cost_text(row)}, "
            f"{row['steps']} steps, {row['seconds']} s")


def run_child(job: dict[str, Any], private: Path, numbers: list[str], poll_s: float,
              snapshot: Callable[[], Any], check_stop: Callable[[], None]) -> int:
    """Start the child, print a safe line per finished task while it runs, and return its exit code. ``snapshot``
    saves the public report as it stands: at every poll, and first of all when the run is stopped. ``check_stop``
    raises when a stop was asked for: before the child starts and at every poll."""
    check_stop()
    printed = 0
    with (private / "child.log").open("wb") as log:
        proc = subprocess.Popen([sys.executable, "-P", "-m", "evals.osworld_v2", "--worker"], stdin=subprocess.PIPE,
                                stdout=log, stderr=log, cwd=private / "cwd", env=child_env(private),
                                start_new_session=True)
        try:
            record_worker(private, proc.pid)
            assert proc.stdin is not None
            with contextlib.suppress(BrokenPipeError):
                proc.stdin.write(json.dumps(job).encode("utf-8"))
                proc.stdin.close()
            running = True
            while running:
                try:
                    proc.wait(poll_s)
                    running = False
                except subprocess.TimeoutExpired:
                    pass
                check_stop()
                rows = read_raw(private).get("results", [])
                for row in rows[printed:]:
                    if safe := public_row(row, numbers):
                        print(task_line(safe), flush=True)
                printed = max(printed, len(rows))
                with contextlib.suppress(OSError):
                    snapshot()
        finally:
            with contextlib.suppress(Exception):  # before the slow stop: a cancelled job may not live that long
                snapshot()
            kill_session(proc)
    return proc.returncode


def _stage(private: Path) -> str:
    try:
        return _word((private / "stage").read_text(encoding="utf-8"), STAGES, "starting") or "starting"
    except OSError:
        return "starting"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evals.osworld_v2", description=(__doc__ or "").splitlines()[0])
    add_list_flag(parser)
    parser.add_argument("--osworld-repo", default=os.environ.get("OSWORLD_REPO", ""),
                        help="OSWorld-V2 checkout at " + tasks_tool.CODE_COMMIT)
    parser.add_argument("--vm-image", default="", help="the unpacked OSWorld V2 Ubuntu image (.qcow2)")
    add_run_flags(parser, SPEC, limit_help="run only the first N tasks",
                  job_minutes_help="print a job timeout in minutes for the chosen tasks and exit (free)")
    parser.set_defaults(max_steps=150, task_timeout=5400.0, max_cost_usd=10.0, max_task_cost_usd=2.0)
    parser.add_argument("--setup-timeout", type=float, default=900.0, help="seconds for one task's setup")
    parser.add_argument("--evaluate-timeout", type=float, default=900.0, help="seconds for one task's evaluator")
    parser.add_argument("--fetch", action="store_true", help="download and check the task files (needs HF_TOKEN)")
    parser.add_argument("--cleanup", action="store_true",
                        help="delete the private folder and the containers of the OSWorld image")
    parser.add_argument("--pins", action="store_true", help="print the code commit and VM image setup installs")
    parser.add_argument("--subset", default="", help="task list file (default: evals/osworld_v2_subset.json)")
    parser.add_argument("--demo", action="store_true", help="one made-up task of ours, a recorded model: free")
    parser.add_argument("--work-dir", default="", help="where the private folder is made (default: your home)")
    parser.add_argument("--keep-private", action="store_true", help="keep the private folder (by hand only)")
    parser.add_argument("--out", default=".var/bench")
    parser.add_argument("--settle-s", type=float, default=EVALUATE_SETTLE_S, help=argparse.SUPPRESS)
    parser.add_argument("--cost-poll-s", type=float, default=COST_POLL_S, help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None, *, opener: Any = None, sleep: Callable[[float], None] = time.sleep) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["--worker"]:
        return worker()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.pins:
        print(pins())
        return 0
    if args.cleanup:
        return cleanup(private_path(args.work_dir))
    if args.fetch and args.demo:
        parser.error("--demo downloads nothing; it takes no --fetch. Nothing ran.")
    for name in ("max_cost_usd", "max_task_cost_usd", "task_timeout", "setup_timeout", "evaluate_timeout"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:  # "nan" would switch a cap off
            parser.error(f"--{name.replace('_', '-')} must be a number above 0. Nothing ran.")
    if args.max_task_cost_usd > args.max_cost_usd:
        parser.error("--max-task-cost-usd is above --max-cost-usd, so no task could start. Nothing ran.")
    check_model_flags(parser, args, unknown_model_end=". Nothing ran.")
    if args.keep_private and os.environ.get("GITHUB_ACTIONS"):
        parser.error("--keep-private is for debugging by hand; it is refused in GitHub Actions. Nothing ran.")
    if args.demo:
        present = [k for k in (*MODEL_KEYS, "HF_TOKEN") if os.environ.get(k)]
        if present:
            parser.error(f"--demo takes no key or token; unset {', '.join(present)}. Nothing ran.")
        if args.subset or args.only or args.limit or args.model or args.gemini_model or args.done_check == "on":
            parser.error("--demo runs its own made-up task only, with no model. Drop the task and model flags.")
    try:
        if args.demo:
            subset = [{"number": DEMO_NUMBER, "sha256": ""}]
        else:
            subset = load_subset(Path(args.subset) if args.subset else SUBSET_FILE)
    except tasks_tool.Stopped as exc:
        parser.error(f"{message_text(exc)}. Nothing ran.")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(f"the task list could not be read: {tasks_tool._error_name(exc)}. Nothing ran.")
    numbers = [t["number"] for t in subset if t["number"].startswith(args.only)]
    if args.limit:
        numbers = numbers[: args.limit]
    if args.list:
        for number in numbers:
            print(number)
        return 0
    if args.job_minutes:
        print(bench_runner.job_minutes(len(numbers), args.task_timeout + args.setup_timeout + args.evaluate_timeout))
        return 0
    if not numbers:
        print("There is no task to run: the OSWorld 2.0 task list (evals/osworld_v2_subset.json) is empty, or "
              "--only matches nothing. Nothing was downloaded.")
        return 1
    if sys.platform == "win32" and not args.fetch:
        parser.error("running needs Linux and Docker. Nothing ran.")
    if not args.osworld_repo or not (Path(args.osworld_repo).expanduser() / "task_loader.py").is_file():
        parser.error("--osworld-repo (or $OSWORLD_REPO) must be an OSWorld-V2 checkout. Nothing ran.")
    repo = Path(args.osworld_repo).expanduser().resolve()
    if args.fetch:
        token = os.environ.get("HF_TOKEN", "").strip()
        if not token:
            parser.error("HF_TOKEN is missing, so the gated task files cannot be read. Nothing ran.")
        return run_fetch(args, subset, numbers, repo, token, opener, sleep)
    if not args.demo and "HF_TOKEN" in os.environ:
        parser.error("HF_TOKEN is set. Task code runs in this step, so only --fetch may have the token: unset it. "
                     "Nothing ran.")
    if not args.vm_image or not Path(args.vm_image).expanduser().is_file():
        parser.error("--vm-image must be the unpacked OSWorld V2 image. Nothing ran.")
    keys = {k: os.environ[k] for k in MODEL_KEYS if os.environ.get(k)}
    if not args.demo:
        needed = ("GEMINI_API_KEY" if not args.model
                  else "ANTHROPIC_API_KEY" if args.model.startswith("claude") else "OPENAI_API_KEY")
        if needed not in keys:
            parser.error(f"{needed} is missing. Nothing ran.")
    return run_parent(args, subset, numbers, repo, keys)


def pins() -> str:
    """``KEY=VALUE`` lines: the one place setup-v2.sh reads what to install."""
    values = {"CODE_COMMIT": tasks_tool.CODE_COMMIT, "IMAGE_URL": IMAGE_URL, "IMAGE_BYTES": IMAGE_BYTES,
              "IMAGE_SHA256": IMAGE_SHA256, "IMAGE_FILE": IMAGE_FILE, "MIN_FREE_GB": MIN_FREE_GB,
              "MIN_RUN_FREE_GB": MIN_RUN_FREE_GB}
    return "\n".join(f"{key}={value}" for key, value in values.items())


def cleanup(private: Path) -> int:
    """Stop a child left running, then delete the private folder and the containers made from the OSWorld image (with
    their anonymous volumes), and no other container."""
    failed = False
    kill_recorded_worker(private)
    try:
        remove_private(private)
    except OSError:
        print("::warning::the private folder could not be deleted")
        failed = True
    if shutil.which("docker") is None:
        print("There is no docker here, so there is no container to remove.")
        return int(failed)
    removed = remove_containers()
    if removed is None:
        print("::warning::the containers of the OSWorld image could not all be removed")
        return 1
    print(f"Removed {removed} containers of the OSWorld image.")
    return int(failed)


@contextlib.contextmanager
def stop_signals() -> Iterator[StopAsked]:
    """A signal that would end the process raises ``KeyboardInterrupt`` instead, once, so clean-up runs. The block calls
    ``check`` on what this yields wherever it waits: the raise itself can be lost (``StopAsked``)."""
    handled = [signal.SIGINT, signal.SIGTERM]
    if sys.platform != "win32":
        handled.append(signal.SIGHUP)
    stop = StopAsked()
    previous = {number: signal.signal(number, stop.handle) for number in handled}
    try:
        yield stop
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


def run_fetch(args: argparse.Namespace, subset: list[dict[str, str]], numbers: list[str], repo: Path, token: str,
              opener: Any, sleep: Callable[[float], None]) -> int:
    """Download and check the chosen tasks into a new private folder. Prints counts only; a failure deletes it."""
    private: Path | None = None
    done = False
    with stop_signals() as stop:
        def pause(seconds: float) -> None:
            sleep(seconds)
            stop.check()

        try:
            private = make_private(private_path(args.work_dir).parent)
            opener = opener or urllib.request.build_opener(tasks_tool.Redirects())
            with warnings.catch_warnings():  # a parser warning repeats characters of the task
                warnings.simplefilter("ignore")
                fetch_tasks(repo, subset, numbers, private, tasks_tool.Hub(token, opener, pause), opener, token, pause,
                            stop.check)
            stop.check()
            write_manifest(private, numbers)
            done = True
            print(f"{len(numbers)} tasks downloaded and checked.", flush=True)
            return 0
        except KeyboardInterrupt:
            print("The fetch was stopped by a signal.")
            return 130
        except tasks_tool.Stopped as exc:
            print(f"stopped: {message_text(exc)}")
            return 1
        except Exception as exc:  # no message and no traceback: either could hold task content
            print(f"stopped: {tasks_tool._error_name(exc)} (stage download)")
            return 1
        finally:
            if private is not None and not done:
                try:
                    remove_private(private)
                except OSError:
                    print("::warning::the private folder could not be deleted")


def print_demo_log(private: Path) -> None:
    """The demo's private logs, for debugging on the free job. Only ``--demo`` calls this: its data is ours. Each
    line is prefixed and defused, so nothing in it can act as a workflow command."""
    paths = [private / "child.log", *sorted((private / "raw").rglob("*.log"))]
    for path in paths:
        if path.is_symlink() or not path.is_file():
            continue
        print(f"demo log| --- {path.name} ---")
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines()[-DEMO_LOG_LINES:]:
            print("demo log| " + line.replace("\r", " ").replace("##[", "## ["))


def run_parent(args: argparse.Namespace, subset: list[dict[str, str]], numbers: list[str], repo: Path,
               keys: dict[str, str]) -> int:
    with stop_signals() as stop:
        return _run(args, subset, numbers, repo, keys, stop.check)


def _run(args: argparse.Namespace, subset: list[dict[str, str]], numbers: list[str], repo: Path,
         keys: dict[str, str], check_stop: Callable[[], None]) -> int:
    started_at = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    private: Path | None = None
    stage = "private folder"
    try:
        if args.demo:
            private = make_private(private_path(args.work_dir).parent)
            shutil.copyfile(DEMO_TASK_FILE, private / "tasks" / f"task_{DEMO_NUMBER}.py")
        else:
            private = private_path(args.work_dir)
            stage = "file check"
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                open_fetched(repo, subset, numbers, private)
        stage = "run"
        raw_args = {k: getattr(args, k) for k in ("model", "gemini_model", "done_check", "max_cost_usd",
                                                  "max_task_cost_usd", "operon_python")}
        config = {
            "private": str(private), "tasks_dir": str(private / "tasks"), "osworld_repo": str(repo),
            "vm_image": str(Path(args.vm_image).expanduser().resolve()), "model": args.model,
            "gemini_model": args.gemini_model, "done_check": args.done_check,
            "demo_recording": str(DEMO_RECORDING) if args.demo else "", "operon_python": args.operon_python,
            **{k: getattr(args, k) for k in ("max_steps", "task_timeout", "setup_timeout", "evaluate_timeout",
                                             "settle_s", "cost_poll_s", "max_task_cost_usd")},
            "args": {**raw_args, "out": str(private / "raw")},
        }
        job = {"config": config, "keys": keys, "tasks": numbers, "suite_size": len(subset)}
        report_file = PublicReport(Path(args.out), private, args, numbers, len(subset), started_at)
        code, stopped = -1, False
        try:
            code = run_child(job, private, numbers, min(1.0, args.cost_poll_s), report_file.save, check_stop)
        except KeyboardInterrupt:
            stopped = True
        stage = "report"
        report, target = report_file.save(finished=True, code=code), report_file.target
        if stopped:
            print("The run was stopped by a signal.")
        elif code != 0:
            print(f"The run ended early: exit code {code}, stage {_stage(private)}.")
        if report["budget_stop"]:
            print("The run cost cap cannot cover another task; no more tasks were started.")
        total = report["summary"]
        print(result_line(report, target))
        if total["steps_without_usage"] or total["unreadable_usage_files"]:
            print(f"Cost is incomplete: {total['steps_without_usage']} steps without usage, "
                  f"{total['unreadable_usage_files']} unreadable usage files.")
        if args.demo:
            count = (_docker("image", "inspect", "--format", "{{len .Config.Volumes}}", IMAGE) or "").strip()
            if count.isdigit():
                print(f"The desktop image declares {count} volumes.")
        if args.demo and not stopped and not (code == 0 and total["passed"] == total["tasks"] == len(numbers)):
            print("The demo did not pass.")
            print_demo_log(private)
            return 1
        if code == 0 and not stopped and no_score(report["results"]):
            print(f"::error::{no_score_line(report['results'])}")
            return 1
        return 130 if stopped else 0 if code == 0 else 1
    except KeyboardInterrupt:
        print(f"The run was stopped by a signal (stage {stage}).")
        return 130
    except tasks_tool.Stopped as exc:
        print(f"stopped: {message_text(exc)}")
        return 1
    except Exception as exc:  # no message and no traceback: either could hold task content
        print(f"stopped: {tasks_tool._error_name(exc)} (stage {stage})")
        return 1
    finally:
        if private is not None:
            if args.keep_private:
                print(f"The private folder is kept: {private}")
            else:
                try:
                    remove_private(private)
                except OSError:
                    print("::warning::the private folder could not be deleted")


if __name__ == "__main__":
    sys.exit(main())
