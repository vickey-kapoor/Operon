"""Replay OSWorld tasks on a free GitHub runner (KAN-249, epic KAN-245): the $0 probe.

This module runs in OSWorld's own Python (``osw-venv``), so it imports only the standard library and
``evals.osworld`` and ``evals.bench_runner`` helpers, and it never imports ``operon``. With ``--probe`` it boots OSWorld's docker
desktop, waits until the screenshot endpoint serves a drawn desktop, prints how long that took, whether ``/dev/kvm`` is
usable and how much disk is left, and writes ``osworld-free-probe.json``. Without ``--probe`` it replays every
``evals/recordings/osw_*.json`` (made from paid OSWorld runs by ``evals.osworld.save_recordings``) on a fresh desktop
per task, scores the end state with OSWorld's own evaluator and writes ``osworld-free-<stamp>.json`` (KAN-249). It exits 1
when a score is worse than the recorded one or a task ended in an error (KAN-667, KAN-515).

The first run (KAN-249) died inside OSWorld's own 300 s wait and its provider then removed the container, so no log was
left. The probe now makes sure the image exists with OSWorld's own download helper, starts the container itself with the
docker CLI (the same image, env, device, volume and ports as OSWorld's docker provider at the pinned commit), polls the
screenshot endpoint for ``--boot-timeout`` seconds, samples ``docker stats`` and the load average, and keeps the logs.
The container is left running for the workflow to copy its full log and remove it.

``--probe --qcow2 PATH`` boots an image that is already on disk (the workflow's OSWorld 2.1 job downloads and checks it
itself), so it needs no OSWorld checkout.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from evals.bench_runner import cut_text, error_text, message_text, wait_for_desktop
from evals.osworld import EVALUATE_SETTLE_S, make_env, task_config

PROBE_FILE = "osworld-free-probe.json"
MIN_SCREENSHOT_BYTES = 200_000
CONTAINER = "osworld-free-probe"
IMAGE_NAME = "happysixd/osworld-docker"
# The manifest digest of the image the probe booted (Docker Hub's `latest`, last pushed 2024-10-17), so a new push
# to that tag cannot change what the probe starts. OSWorld's own provider (the replay's make_env) still asks
# for the unpinned name; see docs/osworld-free.md.
IMAGE_DIGEST = "sha256:0e6497a9295647cf05bf2b2af522fdd79bdeba2737595259cab310a3bcf6baa9"
IMAGE = f"{IMAGE_NAME}@{IMAGE_DIGEST}"
SERVER_PORT = 5000
STATS_EVERY_S = 60.0
POLL_EVERY_S = 3.0
# What OSWorld's docker provider passes at the pinned commit (providers/docker/provider.py).
CONTAINER_ENV = {"DISK_SIZE": "32G", "RAM_SIZE": "4G", "CPU_CORES": "4"}
CONTAINER_PORTS = (8006, 5000, 9222, 8080)

Run = Callable[..., subprocess.CompletedProcess]
Fetch = Callable[[str], tuple[int, int]]
RECORDINGS_DIR = Path(__file__).with_name("recordings")
PLAY_TIMEOUT_S = 1500.0
# The longest one task can take once started (replay_all runs a task twice when its score differs): per attempt a
# desktop reset and boot (allowance), the boot wait (wait_for_desktop's 150 s), the replay (PLAY_TIMEOUT_S), the settle
# and OSWorld's evaluator (allowance). Worst case 2 x (300 + 150 + 1500 + 20 + 60) = 4,060 s, about 68 minutes. The
# workflow's --budget-minutes plus this plus the setup steps (about 30 minutes) must fit its timeout-minutes
# (135 + 68 + 30 = 233 of 240); tests/evals/test_osworld_free.py checks the numbers against the workflow.
RESET_ALLOWANCE_S = 300.0
BOOT_WAIT_S = 150.0
EVALUATE_ALLOWANCE_S = 60.0
WORST_CASE_TASK_S = 2 * (RESET_ALLOWANCE_S + BOOT_WAIT_S + PLAY_TIMEOUT_S + EVALUATE_SETTLE_S
                      + EVALUATE_ALLOWANCE_S)
SETUP_MINUTES = 30


def kvm_access() -> dict[str, Any]:
    """Whether /dev/kvm exists and opens read-write for this user."""
    path = "/dev/kvm"
    if not os.path.exists(path):
        return {"exists": False, "read_write": False}
    try:
        fd = os.open(path, os.O_RDWR)
    except OSError as exc:
        return {"exists": True, "read_write": False, "error": message_text(exc)}
    os.close(fd)
    return {"exists": True, "read_write": True}


def disk_free_gb(path: str = "/") -> float:
    try:
        return round(shutil.disk_usage(path).free / 1e9, 1)
    except OSError:
        return -1.0


def loadavg() -> str:
    try:
        return Path("/proc/loadavg").read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def fetch_screenshot(url: str) -> tuple[int, int]:  # pragma: no cover - needs a running desktop
    """(status, body size) of one screenshot request; (0, 0) when nothing answers."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=15) as response:
            return int(response.status), len(response.read())
    except Exception:  # not up yet: refused, reset, timed out
        return 0, 0


def ensure_vm_image(repo: Path) -> str:  # pragma: no cover - needs OSWorld and a big download
    """Download the VM image with OSWorld's own helper (a no-op when it is there); returns the qcow2 path."""
    sys.path.insert(0, str(repo))
    from desktop_env.providers.docker.manager import DockerVMManager

    return os.path.abspath(DockerVMManager().get_vm_path("Ubuntu", None))


def docker_run_args(qcow2: str, name: str = CONTAINER) -> list[str]:
    args = ["docker", "run", "-d", "--name", name, "--cap-add", "NET_ADMIN"]
    if os.path.exists("/dev/kvm"):
        args += ["--device", "/dev/kvm"]
    else:
        args += ["-e", "KVM=N"]
    for key, value in CONTAINER_ENV.items():
        args += ["-e", f"{key}={value}"]
    args += ["-v", f"{os.path.abspath(qcow2)}:/System.qcow2:ro"]
    for port in CONTAINER_PORTS:
        args += ["-p", f"{port}:{port}"]
    return [*args, IMAGE]


def _text(done: Any) -> str:
    return ((getattr(done, "stdout", "") or "") + (getattr(done, "stderr", "") or "")).strip()


def sample(run: Run, clock: Callable[[], float], started: float, load: Callable[[], str]) -> dict[str, Any]:
    done = run(["docker", "stats", "--no-stream", "--format", "{{json .}}", CONTAINER],
               capture_output=True, text=True, check=False, timeout=60)
    return {"at_seconds": round(clock() - started, 1), "docker_stats": _text(done), "loadavg": load()}


def probe(
    repo: Path,
    out: Path,
    *,
    ensure_image: Callable[[Path], str] = ensure_vm_image,
    run: Run = subprocess.run,
    fetch: Fetch = fetch_screenshot,
    kvm: Callable[[], dict[str, Any]] = kvm_access,
    disk: Callable[[], float] = disk_free_gb,
    load: Callable[[], str] = loadavg,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    boot_timeout_s: float = 1200.0,
) -> dict[str, Any]:
    """Start the desktop container once and report. Always writes ``out``; ``ok`` says whether a drawn desktop came up."""
    result: dict[str, Any] = {"ok": False, "error": None, "kvm": kvm(), "disk_free_gb_before": disk(),
                              "boot_timeout_s": boot_timeout_s, "first_response_seconds": None,
                              "desktop_seconds": None, "desktop_ready": False, "samples": []}
    url = f"http://localhost:{SERVER_PORT}/screenshot"
    try:
        started = clock()
        qcow2 = ensure_image(repo)
        result["image_seconds"] = round(clock() - started, 1)
        started = clock()  # the boot clock starts when the container does
        done = run(docker_run_args(qcow2), capture_output=True, text=True, check=False, timeout=300)
        if done.returncode != 0:
            raise RuntimeError(f"docker run failed ({done.returncode}): {_text(done)}")
        next_sample = STATS_EVERY_S
        while True:
            elapsed = clock() - started
            status, size = fetch(url)
            if status == 200 and result["first_response_seconds"] is None:
                result["first_response_seconds"] = round(elapsed, 1)
            if status == 200 and size >= MIN_SCREENSHOT_BYTES:
                result["desktop_seconds"] = round(elapsed, 1)
                result["desktop_ready"] = result["ok"] = True
                break
            if elapsed >= next_sample:
                result["samples"].append(sample(run, clock, started, load))
                next_sample += STATS_EVERY_S
            if elapsed >= boot_timeout_s:
                result["error"] = (f"no drawn desktop (screenshot over {MIN_SCREENSHOT_BYTES} bytes) within "
                                   f"{boot_timeout_s:.0f} s; first answer at {result['first_response_seconds']}")
                break
            sleep(POLL_EVERY_S)
    except Exception as exc:  # any start failure is the probe's answer
        result["error"] = f"boot failed: {error_text(exc, sys.maxsize)}"
    result["loadavg"] = load()
    if not result["ok"]:
        try:
            result["docker_logs_tail"] = _text(run(["docker", "logs", "--tail", "200", CONTAINER],
                                                   capture_output=True, text=True, check=False, timeout=60))
            out.with_name(out.stem + "-docker-tail.log").write_text(result["docker_logs_tail"] + "\n", encoding="utf-8")
        except Exception as exc:  # the logs are a bonus, the verdict stands
            result["docker_logs_tail"] = f"could not read the logs: {message_text(exc)}"
    result["disk_free_gb_after"] = disk()
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def verdict(recorded: float, score: float, ok: bool) -> str:  # recorded: expected_score when the recording has one
    """better or worse when the score moved; with the recorded score, same when every step matched and
    diverged when a step did not match (the actions drifted but the end state scored as before)."""
    if score > recorded:
        return "better"
    if score < recorded:
        return "worse"
    return "same" if ok else "diverged"


def play(recording: Path, url: str, python: str, run: Run) -> dict[str, Any]:
    """Run ``evals.replay play`` under the Operon interpreter; never raises, returns its JSON (or a stub)."""
    stub: dict[str, Any] = {"ok": False, "matched_steps": 0, "total_steps": 0, "message": "", "status": "",
                            "model_view_changes": None}
    try:
        done = run([python, "-m", "evals.replay", "play", str(recording), "--osworld-url", url, "--json"],
                   cwd=str(Path(__file__).resolve().parent.parent), capture_output=True, text=True,
                   timeout=PLAY_TIMEOUT_S, check=False)
        lines = [ln for ln in (done.stdout or "").splitlines() if ln.startswith("{")]
        if not lines:
            return {**stub, "message": f"replay gave no result (exit {done.returncode}): {cut_text(_text(done), 200, tail=True)}"}
        return {**stub, **json.loads(lines[-1])}
    except Exception as exc:  # a hung or broken replay is that task's row, not the run's end
        return {**stub, "message": "replay failed: " + error_text(exc, 300 - len("replay failed: "))}


def replay_task(env: Any, recording: Path, python: str, *, run: Run, settle_s: float, repo: Path,
                wait: Callable[..., bool] = wait_for_desktop, clock: Callable[[], float] = time.monotonic,
                sleep: Callable[[float], None] = time.sleep) -> dict[str, Any]:
    """One attempt: fresh desktop, replay, settle, OSWorld's evaluator. Never raises, even for an unreadable
    recording. A result with no steps means nothing was replayed: an error, never judged by score (KAN-667). The baseline is ``expected_score`` (KAN-252, in the recording or its ``osworld`` block) when
    there is one, else the score the paid run earned."""
    row: dict[str, Any] = {"task": recording.stem, "recorded_score": 0.0, "score": 0.0, "matched_steps": 0,
                           "total_steps": 0, "model_view_changes": None, "verdict": "diverged", "seconds": 0}
    started = clock()
    try:
        data = json.loads(recording.read_text(encoding="utf-8"))
        meta = data.get("osworld") or {}
        expected = meta.get("expected_score", data.get("expected_score"))
        recorded = float((expected if expected is not None else meta.get("score")) or 0.0)
        row["recorded_score"] = recorded
        env.reset(task_config=task_config(repo, {"domain": meta["domain"], "id": meta["id"]}))
        url = f"http://{env.vm_ip}:{env.server_port}"
        wait(url)
        result = play(recording, url, python, run)
        sleep(settle_s)  # let the apps flush their state to disk before the checker reads it
        row["score"] = float(env.evaluate())
        row.update(matched_steps=result.get("matched_steps", 0), total_steps=result.get("total_steps", 0),
                   model_view_changes=result.get("model_view_changes"), message=result.get("message", ""))
        if row["total_steps"]:
            row["verdict"] = verdict(recorded, row["score"], bool(result.get("ok")))
        else:
            row["error"] = row["message"] or "the replay gave no result"
    except Exception as exc:  # one task must not stop the others
        row["error"] = error_text(exc)
    row["seconds"] = round(clock() - started)
    return row


def _write(report: dict[str, Any], out: Path) -> None:
    counts: dict[str, int] = {}
    for row in report["rows"]:
        counts[row["verdict"]] = counts.get(row["verdict"], 0) + 1
    report["summary"] = counts
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def replay_all(repo: Path, out: Path, python: str, *, recordings: Path = RECORDINGS_DIR,
               env_factory: Callable[[Path], Any] = make_env, run: Run = subprocess.run,
               settle_s: float = EVALUATE_SETTLE_S, wait: Callable[..., bool] = wait_for_desktop,
               clock: Callable[[], float] = time.monotonic,
               sleep: Callable[[float], None] = time.sleep, budget_s: float = 0.0) -> dict[str, Any]:
    """Replay every recording; a row whose score differs from the recording is run once more (the second row
    is the one kept, with ``attempts`` 2). Always writes ``out``."""
    paths = sorted(recordings.glob("osw_*.json"))
    report: dict[str, Any] = {"benchmark": "osworld-free-replay", "created_at": time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()),
                              "tasks": len(paths), "rows": []}
    if not paths:
        report["note"] = "no OSWorld recordings yet"
        print(report["note"])
    else:
        env = env_factory(repo)
        try:
            began = clock()
            for path in paths:
                if budget_s and clock() - began >= budget_s:
                    report["budget_stop"] = {"budget_s": budget_s, "tasks_run": len(report["rows"])}
                    print(f"time budget of {budget_s:.0f} s used; stopping before {path.stem}")
                    break
                row = replay_task(env, path, python, run=run, settle_s=settle_s, repo=repo, wait=wait,
                                  clock=clock, sleep=sleep)
                row["attempts"] = 1
                if row["score"] != row["recorded_score"] or "error" in row:
                    again = replay_task(env, path, python, run=run, settle_s=settle_s, repo=repo, wait=wait,
                                        clock=clock, sleep=sleep)
                    again["attempts"] = 2
                    again["first_score"] = row["score"]
                    row = again
                report["rows"].append(row)
                _write(report, out)  # a job timeout later keeps every finished row
                print(f"{row['verdict']:<8} {row['task']} score {row['score']} (recorded {row['recorded_score']}) "
                      f"steps {row['matched_steps']}/{row['total_steps']} {row['seconds']}s", flush=True)
        finally:
            close = getattr(env, "close", None)
            if close:
                close()
    _write(report, out)
    return report


def main(argv: list[str] | None = None, *, probe_fn: Callable[..., dict[str, Any]] = probe,
         replay_fn: Callable[..., dict[str, Any]] = replay_all) -> int:
    parser = argparse.ArgumentParser(prog="evals.osworld_free", description=__doc__.split("\n")[0])
    parser.add_argument("--probe", action="store_true", help="boot the desktop, report, and exit")
    parser.add_argument("--osworld-repo", default=os.environ.get("OSWORLD_REPO", ""), help="path to an OSWorld checkout")
    parser.add_argument("--qcow2", default="", help="probe this downloaded image (no OSWorld checkout needed)")
    parser.add_argument("--boot-timeout", type=float, default=1200.0, help="seconds to wait for a drawn desktop")
    parser.add_argument("--out", default="", help="where the JSON goes (default: the probe file, or osworld-free-<stamp>.json)")
    parser.add_argument("--budget-minutes", type=float, default=0.0, help="stop starting tasks after this long (0 = no limit)")
    parser.add_argument("--operon-python", default=sys.executable, help="Python that has Operon installed (replay mode)")
    args = parser.parse_args(argv)
    if args.qcow2 and not args.probe:
        print("--qcow2 only goes with --probe", file=sys.stderr)
        return 2
    if args.qcow2 and not Path(args.qcow2).is_file():
        print(f"--qcow2: no image file at {args.qcow2}", file=sys.stderr)
        return 2
    if not args.qcow2 and (not args.osworld_repo or not Path(args.osworld_repo).is_dir()):
        print("--osworld-repo (or OSWORLD_REPO) must name an OSWorld checkout", file=sys.stderr)
        return 2
    if not args.probe:
        target = Path(args.out or f"osworld-free-{time.strftime('%Y%m%dT%H%M%S')}.json")
        report = replay_fn(Path(args.osworld_repo), target, args.operon_python, budget_s=args.budget_minutes * 60)
        print(json.dumps(report["summary"]))
        rows = report["rows"]  # empty while there are no recordings: that is not a failure
        if "budget_stop" in report:
            print(f"::warning::Time budget used: {len(rows)} of {report['tasks']} tasks replayed")
        if rows and all("error" in row for row in rows):
            print("::error::Every recorded task ended in an error, so nothing was replayed.")
            return 1
        errored = [row["task"] for row in rows if "error" in row]
        worse = [row["task"] for row in rows if row.get("verdict") == "worse"]
        if errored:
            print(f"::error::Could not replay: {', '.join(errored)}")
        if worse:
            print(f"::error::Worse score than recorded: {', '.join(worse)}")
        return 1 if errored or worse else 0
    args.out = args.out or PROBE_FILE
    extra: dict[str, Any] = {}
    if args.qcow2:
        image = os.path.abspath(args.qcow2)
        extra["ensure_image"] = lambda _repo: image
    result = probe_fn(Path(args.osworld_repo), Path(args.out), boot_timeout_s=args.boot_timeout, **extra)
    print(json.dumps(result, indent=2))
    if not result.get("ok"):
        print(f"probe failed: {result.get('error') or 'unknown error'}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
