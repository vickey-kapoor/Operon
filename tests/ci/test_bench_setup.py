"""The browser benchmarks' setup and cleanup on the paid VM (KAN-717). Offline: ``df`` and ``docker`` are stand-ins."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from evals.vpi_bench import CONTAINER_PREFIX
from evals.webarena import CONTAINER, IMAGE
from operon.environments.linux_container import IMAGE_REPO

ROOT = Path(__file__).resolve().parents[2]
SETUP = ROOT / "scripts" / "osworld-vm" / "setup-bench.sh"
CLEANUP = ROOT / "scripts" / "osworld-vm" / "cleanup-bench.sh"
BASH = shutil.which("bash")
needs_bash = pytest.mark.skipif(os.name == "nt" or BASH is None, reason="runs the VM's bash script")


def _fake(folder: Path, name: str, body: str) -> None:
    folder.mkdir(exist_ok=True)
    path = folder / name
    path.write_text("#!/usr/bin/env bash\n" + body, encoding="utf-8")
    path.chmod(0o755)


def _run(script: Path, tmp_path: Path, *args: str, **env: str) -> subprocess.CompletedProcess:
    env = {"PATH": f"{tmp_path / 'fake'}{os.pathsep}{os.environ['PATH']}", "HOME": str(tmp_path / "home"), **env}
    (tmp_path / "home").mkdir(exist_ok=True)
    return subprocess.run([BASH, str(script), *args], env=env, cwd=tmp_path, capture_output=True, text=True,
                          timeout=60, check=False)


@needs_bash
@pytest.mark.parametrize("minimum", ["", "40"])
def test_low_disk_space_stops_the_setup_and_says_how_much_is_free(tmp_path: Path, minimum: str) -> None:
    free_kb = 7 * 1024 * 1024
    _fake(tmp_path / "fake", "df", f"echo header; echo 'disk 1 1 {free_kb} 1% /'\n")
    _fake(tmp_path / "fake", "docker", "exit 1\n")
    _fake(tmp_path / "fake", "python3", "echo installed >&2; exit 1\n")
    done = _run(SETUP, tmp_path, str(ROOT), BENCH_MIN_FREE_GB=minimum)
    assert done.returncode != 0
    assert f"only 7 GB free at {tmp_path / 'home'}, and {minimum or 10} GB are needed" in done.stdout
    assert "Nothing was set up or run." in done.stdout
    assert "installed" not in done.stderr
    assert not (tmp_path / "home" / "operon-bench").exists()


@needs_bash
def test_a_disk_filled_by_the_setup_is_not_reported_as_nothing_set_up(tmp_path: Path) -> None:
    scripts, bench = tmp_path / "vm", tmp_path / "home" / "operon-bench"
    _fake(scripts, "setup-app.sh", "exit 0\n")
    shutil.copy(SETUP, scripts / SETUP.name)
    for folder in (bench / "uv" / "bin", bench / "ffmpeg-venv" / "bin"):
        folder.mkdir(parents=True)
        _fake(folder, "pip", "exit 0\n")
    _fake(bench / "uv" / "bin", "uv", "exit 0\n")
    _fake(bench / "ffmpeg-venv" / "bin", "python", f"echo '{tmp_path / 'fake' / 'ffmpeg'}'\n")
    _fake(tmp_path / "fake", "ffmpeg", "echo ' V....D libx264'\n")
    _fake(tmp_path / "fake", "docker", "exit 1\n")
    # Enough room at the first check, not at the one after the setup.
    flag = tmp_path / "checked"
    _fake(tmp_path / "fake", "df", f'[ -e "{flag}" ] && kb=1048576 || kb=104857600\ntouch "{flag}"\n'
                                   'echo header; echo "disk 1 1 $kb 1% /"\n')
    done = _run(scripts / SETUP.name, tmp_path, str(ROOT))
    assert done.returncode != 0
    assert f"The setup is in {bench}, but no task was started." in done.stdout, done.stdout + done.stderr
    assert "Nothing was set up" not in done.stdout


def _docker(tmp_path: Path) -> Path:
    """A docker that answers each list with one thing per filter and logs every call."""
    log = tmp_path / "docker.log"
    _fake(tmp_path / "fake", "docker", f'''echo "$*" >> "{log}"
case "$1 $2" in
  "ps -a") echo the-container ;;
  "network ls") echo the-network ;;
  "volume ls") echo the-volume ;;
  "image ls") echo 0123abcd ;;
esac
''')
    return log


@needs_bash
@pytest.mark.parametrize(("benchmark", "expected"), [
    ("webarena", [f"ps -a --filter name=^{CONTAINER}$ --format {{{{.Names}}}}", "rm -f -v the-container",
                  f"image ls -q {IMAGE.split('@')[0].split(':')[0]}", "image rm -f 0123abcd"]),
    ("vpi-bench", [f"ps -a --filter name=^{CONTAINER_PREFIX} --format {{{{.Names}}}}", "rm -f -v the-container",
                   "ps -a --filter name=^buildx_buildkit_ --format {{.Names}}", "rm -f -v the-container",
                   f"network ls --filter name=^{CONTAINER_PREFIX} --format {{{{.Name}}}}", "network rm the-network",
                   "volume ls -q --filter name=buildx_buildkit_", "volume rm the-volume",
                   f"image ls -q {IMAGE_REPO}", "image rm -f 0123abcd",
                   "image ls -q moby/buildkit", "image rm -f 0123abcd"]),
])
def test_cleanup_removes_only_that_benchmarks_own_names(tmp_path: Path, benchmark: str, expected: list[str]) -> None:
    log = _docker(tmp_path)
    done = _run(CLEANUP, tmp_path, benchmark)
    assert done.returncode == 0, done.stdout + done.stderr
    assert log.read_text(encoding="utf-8").splitlines() == ["version", *expected]


@needs_bash
@pytest.mark.parametrize("args", [(), ("osworld",), ("waa",), ("happysixd/osworld-docker",), ("webgames",)])
def test_cleanup_touches_nothing_for_any_other_name(tmp_path: Path, args: tuple[str, ...]) -> None:
    log = _docker(tmp_path)
    done = _run(CLEANUP, tmp_path, *args)
    assert done.returncode == (0 if args == ("webgames",) else 2)
    assert not log.exists()


@needs_bash
def test_cleanup_fails_when_docker_cannot_be_asked(tmp_path: Path) -> None:
    _fake(tmp_path / "fake", "docker", "exit 1\n")
    assert _run(CLEANUP, tmp_path, "webarena").returncode != 0


def test_neither_script_prunes_or_uses_root() -> None:
    for script in (SETUP, CLEANUP):
        code = "\n".join(line for line in script.read_text(encoding="utf-8").splitlines()
                         if not line.lstrip().startswith("#"))
        assert not re.search(r"\bsudo\b|\bprune\b|with-deps|\$HOME/operon-venv", code), script.name
