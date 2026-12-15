"""Replay OSWorld tasks on a free GitHub runner (KAN-249, epic KAN-245): the $0 probe.

This module runs in OSWorld's own Python (``osw-venv``), so it imports only the standard library and
``evals.osworld`` helpers, and it never imports ``operon``. Only ``--probe`` exists so far: boot OSWorld's docker
desktop, wait until the screenshot endpoint serves a drawn desktop, print how long that took, whether ``/dev/kvm`` is
usable and how much disk is left, and write ``osworld-free-probe.json``. A later package adds the replay loop.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from evals.osworld import make_env, wait_for_desktop

PROBE_FILE = "osworld-free-probe.json"
MIN_SCREENSHOT_BYTES = 200_000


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


def boot_desktop(repo: Path) -> tuple[Any, str]:  # pragma: no cover - needs OSWorld, Docker and KVM
    """Start OSWorld's docker desktop; returns the env and the base URL of its server."""
    env = make_env(repo)
    return env, f"http://{env.vm_ip}:{env.server_port}"


def close_env(env: Any) -> None:
    try:
        env.close()
    except Exception as exc:  # noqa: BLE001 - cleanup must not hide the probe result
        print(f"warning: closing the desktop failed: {exc}", file=sys.stderr)


def probe(
    repo: Path,
    out: Path,
    *,
    boot: Callable[[Path], tuple[Any, str]] = boot_desktop,
    wait: Callable[..., bool] = wait_for_desktop,
    kvm: Callable[[], dict[str, Any]] = kvm_access,
    disk: Callable[[], float] = disk_free_gb,
    clock: Callable[[], float] = time.monotonic,
    boot_timeout_s: float = 600.0,
) -> dict[str, Any]:
    """Boot the desktop once and report. Always writes ``out``; ``ok`` says whether a drawn desktop came up."""
    result: dict[str, Any] = {"ok": False, "error": None, "kvm": kvm(), "disk_free_gb_before": disk()}
    started = clock()
    env = None
    try:
        env, url = boot(repo)
        result["boot_seconds"] = round(clock() - started, 1)
        ready = wait(url, min_bytes=MIN_SCREENSHOT_BYTES, timeout_s=boot_timeout_s)
        result["desktop_seconds"] = round(clock() - started, 1)
        result["desktop_ready"] = bool(ready)
        result["ok"] = bool(ready)
        if not ready:
            result["error"] = f"the screenshot stayed under {MIN_SCREENSHOT_BYTES} bytes for {boot_timeout_s:.0f} s"
    except Exception as exc:  # noqa: BLE001 - any boot failure is the probe's answer
        result["error"] = f"boot failed: {type(exc).__name__}: {exc}"
        result["desktop_ready"] = False
    finally:
        if env is not None:
            close_env(env)
    result["disk_free_gb_after"] = disk()
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None, *, probe_fn: Callable[..., dict[str, Any]] = probe) -> int:
    parser = argparse.ArgumentParser(prog="evals.osworld_free", description=__doc__.split("\n")[0])
    parser.add_argument("--probe", action="store_true", help="boot the desktop, report, and exit")
    parser.add_argument("--osworld-repo", default=os.environ.get("OSWORLD_REPO", ""), help="path to an OSWorld checkout")
    parser.add_argument("--out", default=PROBE_FILE, help="where the probe JSON goes")
    args = parser.parse_args(argv)
    if not args.probe:
        print("only --probe exists so far", file=sys.stderr)
        return 2
    if not args.osworld_repo or not Path(args.osworld_repo).is_dir():
        print("--osworld-repo (or OSWORLD_REPO) must name an OSWorld checkout", file=sys.stderr)
        return 2
    result = probe_fn(Path(args.osworld_repo), Path(args.out))
    print(json.dumps(result, indent=2))
    if not result.get("ok"):
        print(f"probe failed: {result.get('error') or 'unknown error'}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
