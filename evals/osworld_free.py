"""Replay OSWorld tasks on a free GitHub runner (KAN-249, epic KAN-245): the $0 probe.

This module runs in OSWorld's own Python (``osw-venv``), so it imports only the standard library and
``evals.osworld`` helpers, and it never imports ``operon``. Only ``--probe`` exists so far: boot OSWorld's docker
desktop, wait until the screenshot endpoint serves a drawn desktop, print how long that took, whether ``/dev/kvm`` is
usable and how much disk is left, and write ``osworld-free-probe.json``. A later package adds the replay loop.

The first run (KAN-249) died inside OSWorld's own 300 s wait and its provider then removed the container, so no log was
left. The probe now makes sure the image exists with OSWorld's own download helper, starts the container itself with the
docker CLI (the same image, env, device, volume and ports as OSWorld's docker provider at the pinned commit), polls the
screenshot endpoint for ``--boot-timeout`` seconds, samples ``docker stats`` and the load average, and keeps the logs.
The container is left running for the workflow to copy its full log and remove it.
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

PROBE_FILE = "osworld-free-probe.json"
MIN_SCREENSHOT_BYTES = 200_000
CONTAINER = "osworld-free-probe"
IMAGE = "happysixd/osworld-docker"
SERVER_PORT = 5000
STATS_EVERY_S = 60.0
POLL_EVERY_S = 3.0
# What OSWorld's docker provider passes at the pinned commit (providers/docker/provider.py).
CONTAINER_ENV = {"DISK_SIZE": "32G", "RAM_SIZE": "4G", "CPU_CORES": "4"}
CONTAINER_PORTS = (8006, 5000, 9222, 8080)

Run = Callable[..., subprocess.CompletedProcess]
Fetch = Callable[[str], tuple[int, int]]


def kvm_access() -> dict[str, Any]:
    """Whether /dev/kvm exists and opens read-write for this user."""
    path = "/dev/kvm"
    if not os.path.exists(path):
        return {"exists": False, "read_write": False}
    try:
        fd = os.open(path, os.O_RDWR)
    except OSError as exc:
        return {"exists": True, "read_write": False, "error": str(exc)}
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
    except Exception:  # noqa: BLE001 - not up yet: refused, reset, timed out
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
    except Exception as exc:  # noqa: BLE001 - any start failure is the probe's answer
        result["error"] = f"boot failed: {type(exc).__name__}: {exc}"
    result["loadavg"] = load()
    if not result["ok"]:
        try:
            result["docker_logs_tail"] = _text(run(["docker", "logs", "--tail", "200", CONTAINER],
                                                   capture_output=True, text=True, check=False, timeout=60))
            out.with_name(out.stem + "-docker-tail.log").write_text(result["docker_logs_tail"] + "\n", encoding="utf-8")
        except Exception as exc:  # noqa: BLE001 - the logs are a bonus, the verdict stands
            result["docker_logs_tail"] = f"could not read the logs: {exc}"
    result["disk_free_gb_after"] = disk()
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None, *, probe_fn: Callable[..., dict[str, Any]] = probe) -> int:
    parser = argparse.ArgumentParser(prog="evals.osworld_free", description=__doc__.split("\n")[0])
    parser.add_argument("--probe", action="store_true", help="boot the desktop, report, and exit")
    parser.add_argument("--osworld-repo", default=os.environ.get("OSWORLD_REPO", ""), help="path to an OSWorld checkout")
    parser.add_argument("--boot-timeout", type=float, default=1200.0, help="seconds to wait for a drawn desktop")
    parser.add_argument("--out", default=PROBE_FILE, help="where the probe JSON goes")
    args = parser.parse_args(argv)
    if not args.probe:
        print("only --probe exists so far", file=sys.stderr)
        return 2
    if not args.osworld_repo or not Path(args.osworld_repo).is_dir():
        print("--osworld-repo (or OSWORLD_REPO) must name an OSWorld checkout", file=sys.stderr)
        return 2
    result = probe_fn(Path(args.osworld_repo), Path(args.out), boot_timeout_s=args.boot_timeout)
    print(json.dumps(result, indent=2))
    if not result.get("ok"):
        print(f"probe failed: {result.get('error') or 'unknown error'}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
