"""KAN-80 part 1: the dockur-windows provider (offline: docker and the guest are faked)."""

from __future__ import annotations

import os
import subprocess

import pytest

from operon.core import launch_env as launch_env_mod
from operon.environments import dockur_windows as dw
from operon.environments import get_provider, provider_names
from operon.environments.cli import list_environments
from operon.environments.dockur_windows import DockurWindowsProvider
from operon.environments.remote import GuestUnavailableError, RemoteDesktopExecutor


class FakeDocker:
    def __init__(self, *, running=True, image=True, port="127.0.0.1:49200\n", run_rc=0):
        self.calls: list[list[str]] = []
        self.envs: list[dict | None] = []
        self.kwargs: list[dict] = []
        self.running, self.image, self.port, self.run_rc = running, image, port, run_rc

    def __call__(self, argv, **kwargs):
        assert isinstance(argv, list) and argv[0] == "docker"
        assert not kwargs.get("shell")
        args = argv[1:]
        self.calls.append(args)
        self.envs.append(kwargs.get("env"))
        self.kwargs.append(kwargs)
        verb = args[0]
        if verb == "info":
            return _done(0 if self.running else 1, "29.0.0")
        if verb == "image":
            return _done(0 if self.image else 1)
        if verb == "run":
            return _done(self.run_rc, "abc", "" if self.run_rc == 0 else "no such device")
        if verb == "port":
            return _done(0, self.port)
        if verb == "logs":
            return _done(0, "booting windows")
        return _done(0)

    def verbs(self):
        return [c[0] for c in self.calls]


def _done(rc, out="", err=""):
    return subprocess.CompletedProcess([], rc, out, err)


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / "src" / "operon").mkdir(parents=True)
    (root / "src" / "operon" / "__init__.py").write_text("")
    (root / "pyproject.toml").write_text("[project]\nname='operon'\n")
    return root


@pytest.fixture
def kvm(tmp_path):
    path = tmp_path / "kvm"
    path.write_text("")
    return str(path)


@pytest.fixture(autouse=True)
def _linux_clean_env(monkeypatch):
    monkeypatch.setattr(dw.sys, "platform", "linux")
    monkeypatch.setattr(dw.shutil, "which", lambda name: "/usr/bin/docker")
    for name in ("OPERON_TOOLS", "OPERON_DOCKUR_PULL", "OPERON_DOCKUR_PORT", "OPERON_DOCKUR_IMAGE",
                 "OPERON_DOCKUR_STORAGE", "OPERON_DOCKUR_BOOT_TIMEOUT"):
        monkeypatch.delenv(name, raising=False)


def make(tmp_path, repo, kvm, docker=None):
    return DockurWindowsProvider(runner=docker or FakeDocker(), root=repo, work_dir=tmp_path / "work", kvm_path=kvm)


def _healthy(monkeypatch, seen=None):
    def fake_wait(endpoint, token, *, timeout_s):
        if seen is not None:
            seen.update(endpoint=endpoint, token=token, timeout_s=timeout_s)
        return {"ok": True}

    monkeypatch.setattr("operon.environments.remote.wait_for_guest", fake_wait)


# ── registry and listing ────────────────────────────────────────


def test_registered_windows_and_not_on_host():
    p = get_provider("dockur-windows")
    assert isinstance(p, DockurWindowsProvider)
    assert p.platform() == "windows" and p.runs_on_host is False
    assert "dockur-windows" in provider_names()


def test_operon_envs_lists_it_with_its_problems(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(dw.os.path, "exists", lambda path: False)
    monkeypatch.setattr("operon.environments.cli.provider_names", lambda: [name for name in provider_names() if name in ("live", "dockur-windows")])
    list_environments()
    out = capsys.readouterr().out
    assert "dockur-windows" in out and "/dev/kvm is missing" in out


# ── check ───────────────────────────────────────────────────────


def test_check_ready(tmp_path, repo, kvm):
    assert make(tmp_path, repo, kvm).check().ok


def test_check_without_kvm(tmp_path, repo):
    check = make(tmp_path, repo, str(tmp_path / "no-kvm")).check()
    assert not check.ok and "KVM" in check.problems[0] and "no-kvm" in check.problems[0]


def test_check_not_linux(monkeypatch, tmp_path, repo, kvm):
    monkeypatch.setattr(dw.sys, "platform", "win32")
    check = make(tmp_path, repo, kvm).check()
    assert not check.ok and "Linux host" in check.problems[0]


def test_check_without_docker_installed(monkeypatch, tmp_path, repo, kvm):
    monkeypatch.setattr(dw.shutil, "which", lambda name: None)
    p = DockurWindowsProvider(root=repo, work_dir=tmp_path / "w", kvm_path=kvm)  # real runner
    check = p.check()
    assert not check.ok and "Docker is not installed" in check.problems[0]


def test_check_docker_not_running(tmp_path, repo, kvm):
    check = make(tmp_path, repo, kvm, FakeDocker(running=False)).check()
    assert not check.ok and "Docker is not running" in check.problems[0]


def test_check_image_missing_says_how_to_pull_and_pulls_nothing(tmp_path, repo, kvm):
    docker = FakeDocker(image=False)
    check = make(tmp_path, repo, kvm, docker).check()
    assert not check.ok and "docker pull dockurr/windows:" in check.problems[0]
    assert "pull" not in docker.verbs()
    assert not (tmp_path / "work").exists()  # no side effects


def test_check_with_pull_on_does_not_need_the_image(monkeypatch, tmp_path, repo, kvm):
    monkeypatch.setenv("OPERON_DOCKUR_PULL", "on")
    assert make(tmp_path, repo, kvm, FakeDocker(image=False)).check().ok


def test_check_without_image_setting(monkeypatch, tmp_path, repo, kvm):
    monkeypatch.setenv("OPERON_DOCKUR_IMAGE", "  ")  # blank means the default tag
    assert ":" in make(tmp_path, repo, kvm).image


# ── start ───────────────────────────────────────────────────────


def test_start_builds_the_exact_docker_argv(monkeypatch, tmp_path, repo, kvm):
    docker, seen = FakeDocker(), {}
    _healthy(monkeypatch, seen)
    p = make(tmp_path, repo, kvm, docker)
    p.start()
    p.start()  # idempotent
    assert docker.verbs() == ["info", "image", "run", "port"]
    run = docker.calls[2]
    assert run == [
        "run", "-d", "--rm", "--name", p.container, "--pull", "never",
        "--device", kvm, "--device", "/dev/net/tun", "--cap-add", "NET_ADMIN", "--stop-timeout", "120",
        "-p", "127.0.0.1::8765",
        "-e", "VERSION=11", "-e", "RAM_SIZE=4G", "-e", "CPU_CORES=2", "-e", "DISK_SIZE=64G",
        "-v", f"{tmp_path / 'work' / 'storage'}:/storage", "-v", f"{tmp_path / 'work' / 'oem'}:/oem:ro",
        p.image,
    ]
    assert run[run.index("-p") + 1].startswith("127.0.0.1:")  # loopback only
    assert not any(p._token in arg for arg in run)  # no secret on the command line
    assert seen["endpoint"] == "http://127.0.0.1:49200" and seen["token"] == p._token
    assert seen["timeout_s"] == 1800


def test_start_stages_the_oem_folder_and_a_stable_token(monkeypatch, tmp_path, repo, kvm):
    _healthy(monkeypatch)
    p = make(tmp_path, repo, kvm)
    p.start()
    oem = tmp_path / "work" / "oem"
    assert (oem / "token.txt").read_text() == p._token
    assert (oem / "operon" / "pyproject.toml").exists() and (oem / "operon" / "src" / "operon" / "__init__.py").exists()
    bat = (oem / "install.bat").read_text()
    assert "--port 8765" in bat and "localport=8765" in bat and "pip install" in bat
    token_file = tmp_path / "work" / "storage" / dw.TOKEN_FILE
    assert token_file.read_text() == p._token
    # os.name, not sys.platform: the autouse fixture above patches sys.platform to "linux" on every host.
    if os.name != "nt":
        assert token_file.stat().st_mode & 0o077 == 0
    first = p._token
    p.stop()
    p2 = make(tmp_path, repo, kvm)
    p2.start()
    assert p2._token == first  # Windows was installed with it: the same disk keeps the same token


def test_pull_setting_allows_the_download(monkeypatch, tmp_path, repo, kvm):
    monkeypatch.setenv("OPERON_DOCKUR_PULL", "on")
    monkeypatch.setenv("OPERON_DOCKUR_PORT", "9300")
    _healthy(monkeypatch)
    docker = FakeDocker(image=False)
    make(tmp_path, repo, kvm, docker).start()
    run = next(c for c in docker.calls if c[0] == "run")
    assert run[run.index("--pull") + 1] == "missing"
    assert run[run.index("-p") + 1] == "127.0.0.1:9300:8765"


def test_start_refuses_when_check_fails(tmp_path, repo):
    docker = FakeDocker()
    p = make(tmp_path, repo, str(tmp_path / "none"), docker)
    with pytest.raises(RuntimeError, match="not ready.*KVM"):
        p.start()
    assert "run" not in docker.verbs() and p.container is None


def test_every_docker_call_uses_launch_env_and_a_list(monkeypatch, tmp_path, repo, kvm):
    monkeypatch.setenv("SOME_API_KEY_X", "leak")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    _healthy(monkeypatch)
    docker = FakeDocker()
    p = make(tmp_path, repo, kvm, docker)
    p.start()
    p.stop()
    assert docker.envs and all(e == launch_env_mod.launch_env() for e in docker.envs)
    assert all("GEMINI_API_KEY" not in e and "SOME_API_KEY_X" not in e for e in docker.envs)
    assert all(not k.get("shell") for k in docker.kwargs)


def test_docker_run_failure_leaves_nothing_started(monkeypatch, tmp_path, repo, kvm):
    docker = FakeDocker(run_rc=125)
    p = make(tmp_path, repo, kvm, docker)
    with pytest.raises(RuntimeError, match="docker run failed: no such device"):
        p.start()
    assert p.container is None


def test_boot_timeout_cleans_up_and_shows_the_log(monkeypatch, tmp_path, repo, kvm):
    monkeypatch.setenv("OPERON_DOCKUR_BOOT_TIMEOUT", "45")
    seen = {}

    def never(endpoint, token, *, timeout_s):
        seen["timeout_s"] = timeout_s
        raise GuestUnavailableError("guest agent did not start")

    monkeypatch.setattr("operon.environments.remote.wait_for_guest", never)
    docker = FakeDocker()
    p = make(tmp_path, repo, kvm, docker)
    with pytest.raises(RuntimeError, match=r"(?s)did not start.*booting windows"):
        p.start()
    assert seen["timeout_s"] == 45  # the wait is bounded by the setting
    assert docker.verbs()[-2:] == ["stop", "rm"]
    assert p.container is None and p._endpoint is None


def test_no_published_port_cleans_up(tmp_path, repo, kvm):
    docker = FakeDocker(port="")
    p = make(tmp_path, repo, kvm, docker)
    with pytest.raises(RuntimeError, match="no guest port published on 127.0.0.1"):
        p.start()
    assert "rm" in docker.verbs() and p.container is None


def test_a_port_published_on_every_interface_is_refused(monkeypatch, tmp_path, repo, kvm):
    """The guest agent must only be reachable from this machine: a port docker reports on
    0.0.0.0 (or any address but loopback) is not used, and the container is removed."""
    _healthy(monkeypatch)  # a guest that answers: only the address check may refuse
    docker = FakeDocker(port="0.0.0.0:49153\n[::]:49153")
    p = make(tmp_path, repo, kvm, docker)
    with pytest.raises(RuntimeError, match="no guest port published on 127.0.0.1"):
        p.start()
    assert "rm" in docker.verbs() and p.container is None and p._endpoint is None


def test_interrupt_during_wait_still_removes_the_container(monkeypatch, tmp_path, repo, kvm):
    def interrupted(endpoint, token, *, timeout_s):
        raise KeyboardInterrupt

    monkeypatch.setattr("operon.environments.remote.wait_for_guest", interrupted)
    docker = FakeDocker()
    p = make(tmp_path, repo, kvm, docker)
    with pytest.raises(KeyboardInterrupt):
        p.start()
    assert "rm" in docker.verbs() and p.container is None


# ── executor and stop ───────────────────────────────────────────


def test_executor_points_at_loopback_and_allows_secrets(monkeypatch, tmp_path, repo, kvm):
    _healthy(monkeypatch)
    p = make(tmp_path, repo, kvm)
    with pytest.raises(RuntimeError, match="start"):
        p.build_executor()
    p.start()
    executor = p.build_executor()
    assert isinstance(executor, RemoteDesktopExecutor)
    assert executor.base_url == "http://127.0.0.1:49200" and executor._local_endpoint()


def test_stop_removes_the_container_and_is_idempotent(monkeypatch, tmp_path, repo, kvm):
    _healthy(monkeypatch)
    docker = FakeDocker()
    p = make(tmp_path, repo, kvm, docker)
    make(tmp_path, repo, kvm, FakeDocker()).stop()  # never started: no error
    p.start()
    name = p.container
    p.stop()
    p.stop()
    assert docker.verbs().count("rm") == 1
    assert docker.calls[-2:] == [["stop", "-t", "120", name], ["rm", name]] and p.container is None


def test_stop_survives_a_docker_that_times_out(monkeypatch, tmp_path, repo, kvm):
    _healthy(monkeypatch)
    p = make(tmp_path, repo, kvm)
    p.start()

    def boom(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, 1)

    p._run = boom
    p.stop()  # logs a warning, does not raise
    assert p.container is None


def test_stop_is_graceful_and_waits_as_long_as_the_run_flag(monkeypatch, tmp_path, repo, kvm):
    _healthy(monkeypatch)
    docker = FakeDocker()
    p = make(tmp_path, repo, kvm, docker)
    p.start()
    name = p.container
    assert docker.calls[next(i for i, c in enumerate(docker.calls) if c[0] == "run")].count("--stop-timeout") == 1
    p.stop()
    stop = docker.verbs().index("stop")
    assert docker.calls[stop] == ["stop", "-t", "120", name]
    assert docker.kwargs[stop]["timeout"] > 120  # a little above docker's own wait
    assert docker.verbs()[stop + 1] == "rm" and ["rm", "-f", name] not in docker.calls
    assert docker.envs[stop] is not None  # launch_env


@pytest.mark.parametrize("how", ["rc", "timeout"])
def test_a_failed_or_timed_out_graceful_stop_falls_back_to_a_forced_remove(monkeypatch, tmp_path, repo, kvm, how):
    _healthy(monkeypatch)
    docker = FakeDocker()
    p = make(tmp_path, repo, kvm, docker)
    p.start()
    name = p.container
    real = docker.__call__

    def flaky(argv, **kwargs):
        if argv[1] == "stop":
            docker.calls.append(argv[1:])
            if how == "timeout":
                raise subprocess.TimeoutExpired(argv, 150)
            return _done(1, "", "boom")
        return real(argv, **kwargs)

    p._run = flaky
    p.stop()
    assert docker.calls[-2:] == [["stop", "-t", "120", name], ["rm", "-f", name]]
    assert p.container is None


@pytest.mark.parametrize("url", [
    "http://www.python.org/ftp/python.exe",              # not https
    "https://www.python.org/x.exe'; calc; '",            # a quote and a command
    "https://www.python.org/a%20b.exe",                  # % expansion
    "https://www.python.org/a b.exe",                    # whitespace
    "https://www.python.org/a.exe?x=1&y=2",              # ? and &
    "https://www.python.org/a.exe|more",                 # a pipe
    "https://www.python.org/$(calc).exe",                # PowerShell expansion
    'https://www.python.org/a".exe',
])
def test_a_python_url_that_is_not_plain_is_refused_before_it_reaches_install_bat(
    monkeypatch, tmp_path, repo, kvm, url
):
    monkeypatch.setenv("OPERON_DOCKUR_PYTHON_URL", url)
    p = make(tmp_path, repo, kvm)
    with pytest.raises(RuntimeError, match="not a plain https URL"):
        p.install_script()
    assert any("not a plain https URL" in problem for problem in p.check().problems)


def test_the_default_python_url_is_plain(monkeypatch, tmp_path, repo, kvm):
    monkeypatch.delenv("OPERON_DOCKUR_PYTHON_URL", raising=False)
    p = make(tmp_path, repo, kvm)
    assert dw.python_url_problem(p.python_url) is None and p.python_url in p.install_script()
