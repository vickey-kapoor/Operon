"""KAN-80 stage 3: the Linux desktop container provider (offline: docker is faked)."""

from __future__ import annotations

import json
import subprocess

import pytest

from operon.environments import base, docker_guest, get_provider
from operon.environments import linux_container as lc
from operon.environments.linux_container import LinuxContainerProvider, image_tag
from operon.environments.remote import RemoteDesktopExecutor


class FakeDocker:
    """Answers `docker ...` argv lists; records each call."""

    def __init__(self, *, running=True, image=True, port="127.0.0.1:49153\n", run_rc=0):
        self.calls: list[list[str]] = []
        self.envs: list[dict | None] = []
        self.running, self.image, self.port, self.run_rc = running, image, port, run_rc
        self.built = False

    def __call__(self, argv, **kwargs):
        assert argv[0] == "docker"
        args = argv[1:]
        self.calls.append(args)
        self.envs.append(kwargs.get("env"))
        verb = args[0]
        if verb == "info":
            return _done(0 if self.running else 1, "29.0.0")
        if verb == "image":
            return _done(0 if (self.image or self.built) else 1)
        if verb == "build":
            self.built = True
            return _done(0)
        if verb == "run":
            return _done(self.run_rc, "abc123", "" if self.run_rc == 0 else "port is already allocated")
        if verb == "port":
            return _done(0, self.port)
        if verb == "logs":
            return _done(0, "ImportError: no display")
        return _done(0)

    def verbs(self):
        return [c[0] for c in self.calls]


def _done(rc, out="", err=""):
    return subprocess.CompletedProcess([], rc, out, err)


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "docker" / "linux-desktop").mkdir(parents=True)
    (tmp_path / "docker" / "linux-desktop" / "Dockerfile").write_text("FROM python\n")
    (tmp_path / "docker" / "linux-desktop" / "entrypoint.sh").write_text("#!/bin/sh\n")
    (tmp_path / "pyproject.toml").write_text("[project]\nname='operon'\n")
    (tmp_path / "src" / "operon").mkdir(parents=True)
    return tmp_path


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in ("OPERON_CONTAINER_IMAGE", "OPERON_CONTAINER_START_TIMEOUT", "OPERON_CONTAINER_CA_BUNDLE",
                 "OPERON_TOOLS"):
        monkeypatch.delenv(name, raising=False)


def _healthy(monkeypatch, seen=None):
    def fake_wait(endpoint, token, *, timeout_s):
        if seen is not None:
            seen.update(endpoint=endpoint, token=token)
        return {"ok": True}

    monkeypatch.setattr("operon.environments.remote.wait_for_guest", fake_wait)


def test_registered_and_linux():
    provider = get_provider("linux-container")
    assert isinstance(provider, LinuxContainerProvider)
    assert provider.platform() == "linux"
    assert provider.runs_on_host is False


def test_image_tag_follows_the_files_that_shape_it(repo):
    first = image_tag(repo)
    assert first.startswith("operon-linux-desktop:") and len(first.split(":")[1]) == 12
    assert image_tag(repo) == first
    (repo / "pyproject.toml").write_text("[project]\nname='operon'\ndependencies=['x']\n")
    assert image_tag(repo) != first


def test_image_override(monkeypatch, repo):
    monkeypatch.setenv("OPERON_CONTAINER_IMAGE", "me/desktop:1")
    assert LinuxContainerProvider(runner=FakeDocker(), root=repo).image == "me/desktop:1"


# ── check ───────────────────────────────────────────────────────


def test_check_ready_when_docker_runs(repo):
    assert LinuxContainerProvider(runner=FakeDocker(), root=repo).check().ok


def test_check_says_start_docker_when_it_is_not_running(repo):
    check = LinuxContainerProvider(runner=FakeDocker(running=False), root=repo).check()
    assert not check.ok and "Start Docker Desktop" in check.problems[0]


def test_check_without_docker_installed(monkeypatch, repo):
    monkeypatch.setattr(lc.shutil, "which", lambda name: None)
    p = LinuxContainerProvider(root=repo)  # real runner, but no docker on PATH
    check = p.check()
    assert not check.ok and "Install Docker Desktop" in check.problems[0]


def test_check_without_image_or_checkout(monkeypatch):
    monkeypatch.setattr(lc, "source_checkout", lambda: None)
    p = LinuxContainerProvider(runner=FakeDocker(image=False), root=None)
    check = p.check()
    assert not check.ok and "OPERON_CONTAINER_IMAGE" in check.problems[0]


# ── start / stop ────────────────────────────────────────────────


def test_start_runs_a_container_and_builds_a_remote_executor(monkeypatch, repo):
    docker = FakeDocker()
    seen = {}
    _healthy(monkeypatch, seen)
    p = LinuxContainerProvider(runner=docker, root=repo)
    p.start()
    p.start()  # idempotent
    assert docker.verbs() == ["image", "run", "port"]
    run = docker.calls[1]
    assert "--rm" in run and "-d" in run
    assert run[run.index("-p") + 1] == "127.0.0.1::8765"  # loopback only, port picked by docker
    assert run[run.index("-e") + 1] == "OPERON_GUEST_TOKEN"  # value from the environment, not argv
    assert not any(p._token in arg for arg in run)
    assert docker.envs[1]["OPERON_GUEST_TOKEN"] == p._token
    assert f"{repo / 'src'}:/opt/operon-src:ro" in run
    assert run[-1] == p.image
    assert seen == {"endpoint": "http://127.0.0.1:49153", "token": p._token}
    executor = p.build_executor()
    assert isinstance(executor, RemoteDesktopExecutor) and executor.base_url == "http://127.0.0.1:49153"


def test_start_builds_the_image_the_first_time(monkeypatch, repo):
    docker = FakeDocker(image=False)
    _healthy(monkeypatch)
    monkeypatch.setenv("OPERON_CONTAINER_CA_BUNDLE", "/certs/ca.pem")
    LinuxContainerProvider(runner=docker, root=repo).start()
    build = docker.calls[1]
    assert build[0] == "build"
    assert build[build.index("-f") + 1] == str(repo / "docker" / "linux-desktop" / "Dockerfile")
    assert "id=ca_bundle,src=/certs/ca.pem" in build
    assert build[-1] == str(repo)


def test_start_passes_the_hosts_tool_setting(monkeypatch, repo):
    docker = FakeDocker()
    _healthy(monkeypatch)
    monkeypatch.setattr(base, "guest_tools_setting", lambda: "on")
    LinuxContainerProvider(runner=docker, root=repo).start()
    assert "OPERON_TOOLS=on" in docker.calls[1]


def test_start_passes_the_hosts_structure_setting_only_when_on(monkeypatch, repo):
    # Codex on #467: the guest never saw OPERON_STRUCTURE, so its accessibility backend stayed off.
    _healthy(monkeypatch)
    monkeypatch.setenv("OPERON_STRUCTURE", "on")
    on = FakeDocker()
    LinuxContainerProvider(runner=on, root=repo).start()
    assert "OPERON_STRUCTURE=on" in on.calls[1]
    monkeypatch.delenv("OPERON_STRUCTURE")
    off = FakeDocker()
    LinuxContainerProvider(runner=off, root=repo).start()
    assert not any(str(a).startswith("OPERON_STRUCTURE") for a in off.calls[1])


def test_a_failed_docker_run_is_reported(monkeypatch, repo):
    p = LinuxContainerProvider(runner=FakeDocker(run_rc=125), root=repo)
    with pytest.raises(RuntimeError, match="port is already allocated"):
        p.start()
    assert p.container is None


def test_a_guest_that_never_answers_removes_the_container_and_shows_its_log(monkeypatch, repo):
    docker = FakeDocker()

    def never(endpoint, token, *, timeout_s):
        raise RuntimeError("did not start within 120s")

    monkeypatch.setattr("operon.environments.remote.wait_for_guest", never)
    p = LinuxContainerProvider(runner=docker, root=repo)
    with pytest.raises(RuntimeError, match="ImportError: no display"):
        p.start()
    assert docker.verbs()[-1] == "rm" and p.container is None


def test_no_published_port_is_an_error(monkeypatch, repo):
    _healthy(monkeypatch)
    p = LinuxContainerProvider(runner=FakeDocker(port=""), root=repo)
    with pytest.raises(RuntimeError, match="no guest port published on 127.0.0.1"):
        p.start()


def test_stop_removes_the_container_once(monkeypatch, repo):
    docker = FakeDocker()
    _healthy(monkeypatch)
    p = LinuxContainerProvider(runner=docker, root=repo)
    p.start()
    name = p.container
    p.stop()
    p.stop()
    assert docker.calls[-1] == ["rm", "-f", name]
    assert docker.verbs().count("rm") == 1


def test_build_executor_before_start_is_an_error(repo):
    with pytest.raises(RuntimeError, match="start"):
        LinuxContainerProvider(runner=FakeDocker(), root=repo).build_executor()


# ── no internet (KAN-484) ───────────────────────────────────────


class InternalDocker(FakeDocker):
    """A FakeDocker that also answers the network calls of ``no_internet``."""

    def __init__(self, *, internal=True, address="172.30.0.2", attached=None, gateway="172.30.0.1",
                 create_rc=0, rm_rcs=(), interrupt=None, **kwargs):
        super().__init__(**kwargs)
        self.internal, self.address, self.attached, self.gateway = internal, address, attached, gateway
        self.create_rc, self.rm_rcs, self.interrupt = create_rc, list(rm_rcs), interrupt
        self.network = ""

    def __call__(self, argv, **kwargs):
        args = argv[1:]
        if args[0] not in ("network", "inspect"):
            if args[0] == self.interrupt:
                self.calls.append(args)
                raise KeyboardInterrupt
            return super().__call__(argv, **kwargs)
        self.calls.append(args)
        self.envs.append(kwargs.get("env"))
        if args[0] == "inspect":
            names = self.attached if self.attached is not None else [self.network]
            return _done(0, json.dumps({name: {"IPAddress": self.address} for name in names}))
        if args[1] == "create":
            self.network = args[-1]
            if self.interrupt == "network create":
                raise KeyboardInterrupt
            return _done(self.create_rc, "id", "" if self.create_rc == 0 else "no free address pool")
        if args[1] == "inspect":
            config = {"Subnet": "172.30.0.0/16"}
            if self.gateway:
                config["Gateway"] = self.gateway
            return _done(0, json.dumps([{"Internal": self.internal, "IPAM": {"Config": [config]}}]))
        rc = self.rm_rcs.pop(0) if self.rm_rcs else 0
        return _done(rc, "", "" if rc == 0 else "has active endpoints")


@pytest.fixture
def linux_host(monkeypatch):
    monkeypatch.setattr(LinuxContainerProvider, "_host_system", lambda self: "Linux")


@pytest.fixture
def pauses(monkeypatch):
    seen = []
    monkeypatch.setattr(docker_guest.time, "sleep", seen.append)
    return seen


def _isolated(docker, repo):
    return LinuxContainerProvider(runner=docker, root=repo, no_internet=True)


def _assert_cleaned(docker, provider, name):
    """The container was removed, then its network."""
    assert docker.calls[-2:] == [["rm", "-f", name], ["network", "rm", f"{name}-net"]]
    assert provider.container is None and provider.network is None
    assert provider.gateway is None and provider._endpoint is None


def test_no_internet_runs_on_its_own_internal_network(monkeypatch, repo, linux_host):
    docker = InternalDocker()
    seen = {}
    _healthy(monkeypatch, seen)
    p = _isolated(docker, repo)
    assert p.gateway is None
    p.start()
    name = p.container
    assert docker.calls[1] == ["network", "create", "--internal", f"{name}-net"]
    run = docker.calls[2]
    assert run[run.index("--network") + 1] == f"{name}-net" and "-p" not in run
    assert [c[:2] for c in docker.calls[3:]] == [["network", "inspect"], ["inspect", "--format"]]
    assert "port" not in docker.verbs()
    assert seen["endpoint"] == "http://172.30.0.2:8765"
    assert p.gateway == "172.30.0.1"
    assert p.guest_trusted_host() is None and p.build_executor()._trusted_host is None
    p.stop()
    _assert_cleaned(docker, p, name)
    count = len(docker.calls)
    p.stop()
    assert len(docker.calls) == count


@pytest.mark.parametrize("fake, why", [
    ({"address": "10.0.0.5"}, "not a guest address"),
    ({"address": "172.30.0.1"}, "not a guest address"),
    ({"address": ""}, "no usable address"),
    ({"attached": []}, "on no network"),
    ({"attached": ["bridge"]}, "not only"),
    ({"internal": False}, "is not internal"),
    ({"gateway": ""}, "no gateway"),
])
def test_no_internet_refuses_an_unsafe_network(monkeypatch, repo, linux_host, fake, why):
    docker = InternalDocker(**fake)
    _healthy(monkeypatch)
    p = _isolated(docker, repo)
    with pytest.raises(RuntimeError, match=why):
        p.start()
    _assert_cleaned(docker, p, docker.network.removesuffix("-net"))


def test_no_internet_refuses_a_second_network(monkeypatch, repo, linux_host):
    class Two(InternalDocker):
        def __call__(self, argv, **kwargs):
            if argv[1] == "inspect":
                self.attached = [self.network, "bridge"]
            return super().__call__(argv, **kwargs)

    docker = Two()
    _healthy(monkeypatch)
    p = _isolated(docker, repo)
    with pytest.raises(RuntimeError, match="not only"):
        p.start()
    _assert_cleaned(docker, p, docker.network.removesuffix("-net"))


def test_no_internet_cleans_up_a_failed_docker_run(repo, linux_host):
    docker = InternalDocker(run_rc=125)
    p = _isolated(docker, repo)
    with pytest.raises(RuntimeError, match="port is already allocated"):
        p.start()
    _assert_cleaned(docker, p, docker.network.removesuffix("-net"))


def test_no_internet_cleans_up_a_failed_network_create(repo, linux_host):
    docker = InternalDocker(create_rc=1)
    p = _isolated(docker, repo)
    with pytest.raises(RuntimeError, match="linux-container: docker network create failed: no free address pool"):
        p.start()
    assert "run" not in docker.verbs()
    _assert_cleaned(docker, p, docker.network.removesuffix("-net"))


@pytest.mark.parametrize("interrupt", ["run", "network create"])
def test_no_internet_cleans_up_an_interrupt(repo, linux_host, interrupt):
    docker = InternalDocker(interrupt=interrupt)
    p = _isolated(docker, repo)
    with pytest.raises(KeyboardInterrupt):
        p.start()
    _assert_cleaned(docker, p, docker.network.removesuffix("-net"))


def test_no_internet_cleans_up_a_guest_that_never_answers(monkeypatch, repo, linux_host):
    def never(endpoint, token, *, timeout_s):
        raise RuntimeError("did not start within 120s")

    monkeypatch.setattr("operon.environments.remote.wait_for_guest", never)
    docker = InternalDocker()
    p = _isolated(docker, repo)
    with pytest.raises(RuntimeError, match="ImportError: no display"):
        p.start()
    _assert_cleaned(docker, p, docker.network.removesuffix("-net"))


def test_the_network_goes_even_when_removing_the_container_raises(monkeypatch, repo, linux_host):
    docker = InternalDocker()
    _healthy(monkeypatch)
    p = _isolated(docker, repo)
    p.start()
    docker.interrupt = "rm"
    with pytest.raises(KeyboardInterrupt):
        p.stop()
    assert docker.calls[-1] == ["network", "rm", docker.network] and p.network is None


@pytest.mark.parametrize("rm_rcs, warned", [((1,), False), ((1, 1), True)])
def test_a_failed_network_rm_is_retried_once(monkeypatch, repo, linux_host, pauses, caplog, rm_rcs, warned):
    docker = InternalDocker(rm_rcs=rm_rcs)
    _healthy(monkeypatch)
    p = _isolated(docker, repo)
    p.start()
    p.stop()
    assert docker.calls[-2:] == [["network", "rm", docker.network]] * 2
    assert pauses == [docker_guest.NETWORK_RM_PAUSE_S]
    assert (docker.network in caplog.text) is warned


@pytest.mark.parametrize("system", ["Windows", "Darwin"])
def test_no_internet_is_refused_off_linux_before_any_docker_call(monkeypatch, repo, system):
    monkeypatch.setattr(LinuxContainerProvider, "_host_system", lambda self: system)
    docker = InternalDocker()
    p = _isolated(docker, repo)
    check = p.check()
    assert not check.ok and "needs a Linux host" in check.problems[0]
    with pytest.raises(RuntimeError, match="needs a Linux host"):
        p.start()
    assert docker.calls == [] and p.container is None


def test_no_internet_without_a_network_never_publishes_a_port(repo):
    docker = InternalDocker()
    p = _isolated(docker, repo)
    p.container = "operon-desktop-x"
    with pytest.raises(RuntimeError, match="no internal network"):
        p.run_args()
    assert docker.calls == []
    p.network = "operon-desktop-x-net"
    assert "-p" not in p.run_args()


def test_without_the_option_the_docker_calls_are_unchanged(monkeypatch, repo):
    docker = FakeDocker()
    _healthy(monkeypatch)
    p = LinuxContainerProvider(runner=docker, root=repo)
    p.start()
    name, image = p.container, p.image
    assert p.gateway is None
    p.stop()
    assert docker.verbs() == ["image", "run", "port", "rm"]
    assert docker.calls[1] == [
        "run", "-d", "--rm", "--name", name, "-p", "127.0.0.1::8765", "--shm-size", "1g",
        "-e", "OPERON_GUEST_TOKEN", "-v", f"{repo / 'src'}:/opt/operon-src:ro", image,
    ]
