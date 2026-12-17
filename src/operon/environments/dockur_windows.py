"""Windows in a local container (KAN-80, part 1): the ``dockur/windows`` image.

``start()`` runs one ``dockurr/windows`` container (QEMU/KVM inside, so it needs a Linux
host with ``/dev/kvm``). The container gets two folders:

* ``/storage``: the Windows disk. It is kept between starts (the first start installs
  Windows, which takes a while; later starts only boot it).
* ``/oem``: dockur's install hook. dockur copies it to ``C:\\OEM`` and runs ``install.bat``
  once, after Windows is installed (ASSUMPTION: this is dockur's documented OEM mechanism;
  check the image's README for the tag you pin). Our ``install.bat`` installs Python, installs
  Operon from the copy of the source checkout in the same folder, opens the guest port in the
  Windows firewall and registers a logon task that runs ``operon guest``.

Because the install runs once per disk, the guest token belongs to the disk: it is created
the first time and kept next to it (owner-only), and reused while that disk is. It never
goes on a command line or in the container's environment. The guest port is published on
127.0.0.1 only. The Gemini key, ``.env`` and ``~/.operon`` never go in.

Nothing is pulled unless ``OPERON_DOCKUR_PULL=on``. Every subprocess gets ``env=launch_env()``.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import sys
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path

from operon.core.launch_env import launch_env
from operon.core.paths import source_checkout, user_config_dir
from operon.core.settings import get_settings
from operon.environments.base import (
    EnvironmentProvider,
    ProviderCheck,
    guest_tools_setting,
)
from operon.environments.guest import DEFAULT_GUEST_PORT, new_token

logger = logging.getLogger(__name__)

#: Seconds docker waits for Windows to shut down before it kills the container.
STOP_TIMEOUT_S = 120

#: A plain https URL: letters, digits and . - _ ~ + / only (and a port). Nothing a batch file or PowerShell
#: would read as quoting, expansion or a command separator.
_PLAIN_HTTPS_URL = re.compile(r"^https://[A-Za-z0-9.-]+(:[0-9]{1,5})?(/[A-Za-z0-9._~+/-]*)?$")


def python_url_problem(url: str) -> str | None:
    """Why ``url`` may not go into install.bat (None when it is fine)."""
    if _PLAIN_HTTPS_URL.match(url or ""):
        return None
    return (
        f"OPERON_DOCKUR_PYTHON_URL={url!r} is not a plain https URL: it is pasted into a Windows batch file, "
        "so it may hold only letters, digits and . - _ ~ + / (and a port), with no quote, %, space, ? or & ."
    )


KVM_DEVICE = "/dev/kvm"
TOKEN_FILE = "operon-guest.token"
_GUEST_DIR = r"C:\operon-guest"

Runner = Callable[..., subprocess.CompletedProcess]


class DockurWindowsProvider(EnvironmentProvider):
    name = "dockur-windows"
    summary = "Windows in a local Docker container (dockur/windows); needs a Linux host with KVM."
    runs_on_host = False
    throwaway = True

    def __init__(self, *, runner: Runner | None = None, root: Path | None = None,
                 work_dir: Path | None = None, kvm_path: str = KVM_DEVICE) -> None:
        self._run = runner or subprocess.run
        self.root = root if root is not None else source_checkout()
        self.work_dir = work_dir or (user_config_dir() / "dockur-windows")
        self.kvm_path = kvm_path
        s = get_settings()
        self.image = s.dockur_image
        self.pull = s.dockur_pull
        self.port = s.dockur_port
        self.ram, self.cpus, self.disk, self.version = s.dockur_ram, s.dockur_cpus, s.dockur_disk, s.dockur_version
        self.python_url = s.dockur_python_url
        self.boot_timeout_s = s.dockur_boot_timeout
        self.storage = Path(s.dockur_storage) if s.dockur_storage else self.work_dir / "storage"
        self.oem = self.work_dir / "oem"
        self.container: str | None = None
        self._token: str | None = None
        self._endpoint: str | None = None

    def platform(self) -> str:
        return "windows"

    # ── docker ───────────────────────────────────────────────────

    def _docker(self, args: Sequence[str], *, timeout: float = 60) -> subprocess.CompletedProcess:
        return self._run(
            ["docker", *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=launch_env(),
            check=False,
        )

    # ── check (no side effects) ──────────────────────────────────

    def check(self) -> ProviderCheck:
        problems: list[str] = []
        if not sys.platform.startswith("linux"):
            problems.append("dockur-windows needs a Linux host with KVM; this machine is not Linux.")
        elif not os.path.exists(self.kvm_path):
            problems.append(
                f"{self.kvm_path} is missing: turn on hardware virtualization (KVM) for this machine "
                "(inside a VM, nested virtualization)."
            )
        if not self.image:
            problems.append("No image: set OPERON_DOCKUR_IMAGE to a pinned dockurr/windows tag.")
        if self.root is None:
            problems.append("The guest installs Operon from a source checkout, and this is not one.")
        url_problem = python_url_problem(self.python_url)
        if url_problem:
            problems.append(url_problem)
        if shutil.which("docker") is None and self._run is subprocess.run:
            problems.append("Docker is not installed.")
            return ProviderCheck(False, tuple(problems))
        try:
            info = self._docker(["info", "--format", "{{.ServerVersion}}"], timeout=20)
        except (OSError, subprocess.TimeoutExpired) as exc:
            problems.append(f"Docker did not answer ({exc}).")
            return ProviderCheck(False, tuple(problems))
        if info.returncode != 0:
            problems.append("Docker is not running.")
        elif self.image and not self.pull and self._docker(["image", "inspect", self.image]).returncode != 0:
            problems.append(
                f"The image {self.image} is not downloaded. Run `docker pull {self.image}`, "
                "or set OPERON_DOCKUR_PULL=on to let Operon download it."
            )
        return ProviderCheck(ok=not problems, problems=tuple(problems))

    # ── staging ──────────────────────────────────────────────────

    def install_script(self) -> str:
        """``install.bat``: runs once inside Windows after dockur installs it."""
        url_problem = python_url_problem(self.python_url)
        if url_problem:
            raise RuntimeError("dockur-windows: " + url_problem)
        tools = guest_tools_setting()
        port = DEFAULT_GUEST_PORT
        lines = [
            "@echo off",
            f'mkdir "{_GUEST_DIR}" 2>nul',
            f'copy /Y "C:\\OEM\\token.txt" "{_GUEST_DIR}\\token.txt" >nul',
            f'netsh advfirewall firewall add rule name="Operon guest" dir=in action=allow protocol=TCP localport={port} >nul',
            f'powershell -NoProfile -Command "Invoke-WebRequest -UseBasicParsing \'{self.python_url}\' '
            f'-OutFile \'{_GUEST_DIR}\\python-setup.exe\'"',
            f'"{_GUEST_DIR}\\python-setup.exe" /quiet InstallAllUsers=1 PrependPath=1 Include_test=0',
            'py -3 -m pip install "C:\\OEM\\operon"',
        ]
        if tools:
            lines.append(f"setx /M OPERON_TOOLS {tools}")
        lines += [
            f'schtasks /Create /F /SC ONLOGON /RL HIGHEST /TN OperonGuest /TR "py -3 '
            f'-m operon.cli guest --port {port} --token-file {_GUEST_DIR}\\token.txt --log-file {_GUEST_DIR}\\guest.log"',
            "schtasks /Run /TN OperonGuest",
            "",
        ]
        return "\r\n".join(lines)

    def _read_or_make_token(self) -> str:
        self.storage.mkdir(parents=True, exist_ok=True)
        path = self.storage / TOKEN_FILE
        if path.exists():
            existing = path.read_text(encoding="utf-8").strip()
            if existing:
                try:
                    os.chmod(path, 0o600)  # a file left readable by others is tightened (no-op on Windows)
                except OSError:
                    logger.warning("dockur-windows: could not restrict %s to its owner", path, exc_info=True)
                return existing
        token = new_token()
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(token)
        return token

    def stage(self) -> None:
        """Write the OEM folder: install.bat, the token and a copy of the source to install."""
        assert self.root is not None and self._token is not None
        if self.oem.exists():
            shutil.rmtree(self.oem)
        (self.oem / "operon").mkdir(parents=True)
        (self.oem / "install.bat").write_text(self.install_script(), encoding="utf-8")
        token_path = self.oem / "token.txt"
        fd = os.open(token_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(self._token)
        shutil.copy2(self.root / "pyproject.toml", self.oem / "operon" / "pyproject.toml")
        shutil.copytree(self.root / "src", self.oem / "operon" / "src", dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    def run_args(self) -> list[str]:
        """``docker run`` arguments. No secret is in them: the token is in the OEM folder."""
        assert self.container is not None
        publish = f"127.0.0.1:{self.port or ''}:{DEFAULT_GUEST_PORT}"
        return [
            "run", "-d", "--rm",
            "--name", self.container,
            "--pull", "missing" if self.pull else "never",
            "--device", self.kvm_path,
            "--device", "/dev/net/tun",
            "--cap-add", "NET_ADMIN",
            "--stop-timeout", str(STOP_TIMEOUT_S),
            "-p", publish,
            "-e", f"VERSION={self.version}",
            "-e", f"RAM_SIZE={self.ram}",
            "-e", f"CPU_CORES={self.cpus}",
            "-e", f"DISK_SIZE={self.disk}",
            "-v", f"{self.storage}:/storage",
            "-v", f"{self.oem}:/oem:ro",
            self.image,
        ]

    def published_endpoint(self) -> str:
        out = self._docker(["port", self.container or "", f"{DEFAULT_GUEST_PORT}/tcp"]).stdout or ""
        for line in out.splitlines():
            host, _, port = line.strip().rpartition(":")
            # Only a loopback publish counts: run_args binds 127.0.0.1, and a port docker reports
            # on any other address would expose the guest agent beyond this machine.
            if port.isdigit() and host == "127.0.0.1":
                return f"http://127.0.0.1:{port}"
        raise RuntimeError(
            f"dockur-windows: no guest port published on 127.0.0.1 ({out.strip() or 'docker port said nothing'})"
        )

    # ── lifecycle ────────────────────────────────────────────────

    def start(self) -> None:
        if self.container is not None:
            return
        verdict = self.check()
        if not verdict.ok:
            raise RuntimeError("dockur-windows: not ready: " + " ".join(verdict.problems))
        self._token = self._read_or_make_token()
        self.stage()
        self.container = f"operon-dockur-{uuid.uuid4().hex[:8]}"
        try:
            result = self._docker(self.run_args(), timeout=300 if self.pull else 120)
        except BaseException:
            self.stop()
            raise
        if result.returncode != 0:
            message = (result.stderr or result.stdout or "").strip()
            self.container = None
            raise RuntimeError(f"dockur-windows: docker run failed: {message}")
        try:
            self._endpoint = self.published_endpoint()
            from operon.environments.remote import wait_for_guest

            wait_for_guest(self._endpoint, self._token, timeout_s=self.boot_timeout_s)
        except BaseException as exc:
            logs = ""
            try:
                logs = self._docker(["logs", "--tail", "30", self.container or ""]).stdout or ""
            except (OSError, subprocess.TimeoutExpired):
                pass
            self.stop()
            if isinstance(exc, Exception):
                raise RuntimeError(f"{exc}\nContainer log:\n{logs.strip()}") from exc
            raise
        logger.info("dockur-windows: %s ready at %s", self.container, self._endpoint)

    def build_executor(self):
        if self._endpoint is None or self._token is None:
            raise RuntimeError("dockur-windows: start() must finish before build_executor()")
        from operon.environments.remote import RemoteDesktopExecutor

        # The endpoint is on loopback, so a secret may be sent to it (secret_endpoint_ok).
        return RemoteDesktopExecutor(self._endpoint, self._token)

    def stop(self) -> None:
        if self.container is None:
            return
        name, self.container, self._endpoint = self.container, None, None
        # A graceful stop first: this provider keeps its Windows disk between starts, and `rm -f` is a
        # SIGKILL that can lose buffered writes. Force-remove only when the graceful stop fails.
        graceful = False
        try:
            stopped = self._docker(["stop", "-t", str(STOP_TIMEOUT_S), name], timeout=STOP_TIMEOUT_S + 30)
            graceful = stopped.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            logger.warning("dockur-windows: graceful stop of %s failed; forcing removal", name, exc_info=True)
        try:
            self._docker(["rm", name] if graceful else ["rm", "-f", name], timeout=180)
        except (OSError, subprocess.TimeoutExpired):
            logger.warning("dockur-windows: could not remove %s", name, exc_info=True)
