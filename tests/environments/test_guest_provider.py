"""KAN-374: every guest-machine environment shares one lifecycle (GuestProvider), offline."""

from __future__ import annotations

import pytest

from operon.environments import base
from operon.environments.base import GuestProvider
from operon.environments.linux_container import LinuxContainerProvider
from operon.environments.registry import _PROVIDERS, get_provider
from tests.environments.test_linux_container import FakeDocker


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "docker" / "linux-desktop").mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text("[project]\nname='operon'\n")
    (tmp_path / "src" / "operon").mkdir(parents=True)
    return tmp_path


def test_every_guest_machine_provider_subclasses_guest_provider():
    """A provider that runs on a guest machine must not copy the guest lifecycle by hand: the copies drifted
    (linux-container still accepted a port published on 0.0.0.0 after dockur-windows was fixed)."""
    for name in _PROVIDERS:
        provider = get_provider(name)
        if provider.runs_on_host or provider.external_machine:
            continue
        assert isinstance(provider, GuestProvider), (
            f"{name}: subclass GuestProvider instead of copying the guest lifecycle"
        )


def test_build_executor_needs_a_finished_start(repo):
    provider = LinuxContainerProvider(runner=FakeDocker(), root=repo)
    with pytest.raises(RuntimeError, match="linux-container: start\\(\\) must finish before build_executor\\(\\)"):
        provider.build_executor()


def test_a_port_published_on_every_interface_is_refused_by_linux_too(monkeypatch, repo):
    monkeypatch.setattr("operon.environments.remote.wait_for_guest", lambda *a, **k: {"ok": True})
    docker = FakeDocker(port="0.0.0.0:49153\n[::]:49153")
    provider = LinuxContainerProvider(runner=docker, root=repo)
    with pytest.raises(RuntimeError, match="no guest port published on 127.0.0.1"):
        provider.start()
    assert "rm" in docker.verbs() and provider.container is None and provider._endpoint is None


def test_an_interrupt_during_docker_run_removes_the_container(repo):
    class Interrupted(FakeDocker):
        def __call__(self, argv, **kwargs):
            if argv[1] == "run":
                self.calls.append(argv[1:])
                raise KeyboardInterrupt
            return super().__call__(argv, **kwargs)

    docker = Interrupted()
    provider = LinuxContainerProvider(runner=docker, root=repo)
    with pytest.raises(KeyboardInterrupt):
        provider.start()
    assert docker.calls[-1][:2] == ["rm", "-f"] and provider.container is None


def test_a_failed_wait_adds_the_guest_log_and_stops(monkeypatch, repo):
    def never(*args, **kwargs):
        raise RuntimeError("guest did not answer")

    monkeypatch.setattr("operon.environments.remote.wait_for_guest", never)
    docker = FakeDocker()
    provider = LinuxContainerProvider(runner=docker, root=repo)
    with pytest.raises(RuntimeError, match="guest did not answer\nContainer log:\nImportError: no display"):
        provider.start()
    assert "rm" in docker.verbs() and provider.container is None


def test_guest_env_passes_structure_only_to_a_guest_that_reads_it(monkeypatch, repo):
    monkeypatch.setattr(base, "guest_tools_setting", lambda: "all")
    monkeypatch.setenv("OPERON_STRUCTURE", "on")
    linux = LinuxContainerProvider(runner=FakeDocker(), root=repo)
    assert linux.guest_env() == {"OPERON_TOOLS": "all", "OPERON_STRUCTURE": "on"}
    assert get_provider("dockur-windows").guest_env() == {"OPERON_TOOLS": "all"}


def test_a_cancel_during_the_wait_stops_without_reading_the_logs(monkeypatch, repo):
    def cancelled(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr("operon.environments.remote.wait_for_guest", cancelled)
    docker = FakeDocker()
    provider = LinuxContainerProvider(runner=docker, root=repo)
    with pytest.raises(KeyboardInterrupt):
        provider.start()
    assert "logs" not in docker.verbs() and docker.verbs()[-1] == "rm" and provider.container is None


def test_an_interrupt_inside_the_log_read_still_stops(monkeypatch, repo):
    def fails(*args, **kwargs):
        raise RuntimeError("guest did not answer")

    monkeypatch.setattr("operon.environments.remote.wait_for_guest", fails)

    class InterruptedLogs(FakeDocker):
        def __call__(self, argv, **kwargs):
            if argv[1] == "logs":
                self.calls.append(argv[1:])
                raise KeyboardInterrupt
            return super().__call__(argv, **kwargs)

    docker = InterruptedLogs()
    provider = LinuxContainerProvider(runner=docker, root=repo)
    with pytest.raises(KeyboardInterrupt):
        provider.start()
    assert docker.verbs()[-1] == "rm" and provider.container is None
