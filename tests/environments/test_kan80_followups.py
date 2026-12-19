"""KAN-80 follow-ups: billed and throwaway providers, safer cleanup and process environments (offline)."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from types import SimpleNamespace

import httpx
import pytest

from operon.api.runtime import loops
from operon.core.runtime import current_runtime
from operon.environments import EnvironmentProvider, ProviderCheck, get_provider
from operon.environments import cli as env_cli
from operon.environments import dockur_windows as dw
from operon.environments import linux_container as lc
from operon.environments import windows_sandbox as ws
from operon.environments.windows365 import GraphCloudPc, Windows365Provider

SECRET_NAME = "GEMINI_API_KEY"


@pytest.fixture(autouse=True)
def _no_built_runtime(monkeypatch):
    monkeypatch.setattr(current_runtime(), "desktop_provider", None)
    for name in ("OPERON_W365_POWER", "OPERON_ENVIRONMENT"):
        monkeypatch.delenv(name, raising=False)


# ── attributes ──────────────────────────────────────────────────

ALL = [("live", False), ("azure-vm", False), ("windows365", False), ("windows-sandbox", True),
       ("linux-container", True), ("dockur-windows", True), ("osworld", True), ("waa", True)]


@pytest.mark.parametrize(("name", "throwaway"), ALL)
def test_throwaway_per_provider(name, throwaway):
    assert get_provider(name).throwaway is throwaway


def test_billed_is_true_for_azure_and_follows_the_power_setting_for_windows365(monkeypatch):
    assert get_provider("azure-vm").billed is True
    assert get_provider("windows365").billed is False
    monkeypatch.setenv("OPERON_W365_POWER", "true")
    assert get_provider("windows365").billed is True
    for name in ("live", "windows-sandbox", "linux-container", "dockur-windows", "osworld", "waa"):
        assert get_provider(name).billed is False


# ── operon envs --try asks before a billed start ────────────────


class _Billed(EnvironmentProvider):
    name = "billed-fake"
    billed = True

    def __init__(self):
        self.calls: list[str] = []

    def platform(self):
        return "windows"

    def check(self):
        self.calls.append("check")
        return ProviderCheck(ok=True)

    def start(self):
        self.calls.append("start")
        raise RuntimeError("stop here")

    def build_executor(self):
        raise AssertionError

    def stop(self):
        self.calls.append("stop")


def test_try_a_billed_environment_refuses_without_yes_and_starts_nothing(monkeypatch, capsys):
    fake = _Billed()
    monkeypatch.setattr(env_cli, "get_provider", lambda name: fake)
    assert env_cli.try_environment("billed-fake") == 2
    out = capsys.readouterr().out
    assert "COST" in out and "--yes" in out
    assert fake.calls == ["check"]


def test_try_a_billed_environment_with_yes_prints_the_cost_before_it_starts(monkeypatch, capsys):
    fake = _Billed()
    monkeypatch.setattr(env_cli, "get_provider", lambda name: fake)
    assert env_cli.try_environment("billed-fake", yes=True) == 1
    out = capsys.readouterr().out
    assert out.index("COST") < out.index("starting")
    assert fake.calls == ["check", "start", "stop"]


def test_the_envs_command_passes_yes_on(monkeypatch):
    seen = []
    monkeypatch.setattr(env_cli, "try_environment", lambda name, yes=False: seen.append((name, yes)) or 0)
    from operon import cli

    assert cli.main(["envs", "--try", "azure-vm", "--yes"]) == 0
    assert cli.main(["envs", "--try", "azure-vm"]) == 0
    assert seen == [("azure-vm", True), ("azure-vm", False)]


def test_try_windows365_asks_only_when_power_is_on(monkeypatch, capsys):
    monkeypatch.setenv("OPERON_W365_POWER", "true")
    monkeypatch.setattr(Windows365Provider, "check", lambda self: ProviderCheck(ok=True))
    assert env_cli.try_environment("windows365") == 2
    assert "COST" in capsys.readouterr().out


def test_the_try_wording_does_not_call_a_billed_start_free():
    assert "free smoke test" not in (env_cli.__doc__ or "")


# ── a billed provider is not started at API boot ────────────────


def test_a_billed_environment_does_not_start_at_boot(monkeypatch):
    from operon.api import server

    monkeypatch.setattr("operon.environments.get_provider", lambda name=None: get_provider("azure-vm"))
    assert server._starts_at_boot() is False
    monkeypatch.setattr("operon.environments.get_provider", lambda name=None: get_provider("windows-sandbox"))
    assert server._starts_at_boot() is True


def test_an_unknown_environment_still_reaches_the_boot_start(monkeypatch):
    from operon.api import server

    def unknown(name=None):
        raise ValueError("not a known environment")

    monkeypatch.setattr("operon.environments.get_provider", unknown)
    assert server._starts_at_boot() is True


# ── a failed stop of a billed provider is loud ──────────────────


class _FailingStop(EnvironmentProvider):
    name = "failing"

    def __init__(self, billed):
        self._b = billed

    @property
    def billed(self):
        return self._b

    def platform(self):
        return "windows"

    def build_executor(self):
        raise AssertionError

    def stop(self):
        raise OSError("az is gone")


def test_a_failed_stop_of_a_billed_provider_is_an_error_on_stderr(monkeypatch, capsys, caplog):
    monkeypatch.setattr(current_runtime(), "desktop_provider", _FailingStop(True))
    with caplog.at_level("WARNING"):
        asyncio.run(loops.close_built_runtime())
    assert "still be billing" in capsys.readouterr().err
    assert [r.levelname for r in caplog.records if "az is gone" in r.getMessage()] == ["ERROR"]


def test_a_failed_stop_of_a_free_provider_stays_a_warning(monkeypatch, capsys, caplog):
    monkeypatch.setattr(current_runtime(), "desktop_provider", _FailingStop(False))
    with caplog.at_level("WARNING"):
        asyncio.run(loops.close_built_runtime())
    assert capsys.readouterr().err == ""
    assert [r.levelname for r in caplog.records if "az is gone" in r.getMessage()] == ["WARNING"]


# ── windows365: Ctrl+C after power on still powers off ──────────


def test_windows365_interrupt_after_power_on_powers_off(monkeypatch):
    for name, value in (("W365_GRAPH_TOKEN", "g"), ("W365_GUEST_TOKEN", "t"), ("OPERON_W365_CLOUD_PC_ID", "pc1"),
                        ("OPERON_W365_GUEST_URL", "http://127.0.0.1:18765"), ("OPERON_W365_POWER", "true")):
        monkeypatch.setenv(name, value)
    seen = []

    def handler(request):
        seen.append(request.url.path)
        return httpx.Response(200, json={})

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    p = Windows365Provider(graph=GraphCloudPc("g", transport=httpx.MockTransport(handler)), wait=interrupted,
                           start_timeout_s=1)
    with pytest.raises(KeyboardInterrupt):
        p.start()
    assert seen[-1].endswith("powerOff")


def test_windows365_start_timeout_is_clamped(monkeypatch):
    from operon.core.settings import get_settings

    monkeypatch.setenv("OPERON_W365_START_TIMEOUT", "99999999")
    assert get_settings().w365_start_timeout == 3600
    monkeypatch.setenv("OPERON_W365_START_TIMEOUT", "-5")
    assert get_settings().w365_start_timeout == 5


# ── the agent loop hides windows only on a throwaway machine ────


def _clear(provider, monkeypatch, env_name=None):
    from operon.agent.loop import AgentLoop
    from operon.models.common import RunTaskRequest

    monkeypatch.setattr(current_runtime(), "desktop_provider", provider)
    if env_name:
        monkeypatch.setenv("OPERON_ENVIRONMENT", env_name)
    return AgentLoop._should_clear_desktop(RunTaskRequest(intent="x"))


@pytest.mark.parametrize(("name", "expected"), ALL)
def test_clear_desktop_follows_the_built_provider(monkeypatch, name, expected):
    assert _clear(get_provider(name), monkeypatch) is expected


@pytest.mark.parametrize(("name", "expected"), ALL)
def test_clear_desktop_without_a_built_provider_uses_the_setting(monkeypatch, name, expected):
    assert _clear(None, monkeypatch, name) is expected


def test_clear_desktop_for_a_provider_with_no_attribute_keeps_the_old_name_rule(monkeypatch):
    assert _clear(SimpleNamespace(name="something-else"), monkeypatch) is True
    assert _clear(SimpleNamespace(name="live"), monkeypatch) is False


# ── processes get launch_env(), not the host environment ────────


def _seed_secret(monkeypatch):
    monkeypatch.setenv(SECRET_NAME, "fake-test-key")
    monkeypatch.setenv("DOCKER_HOST", "tcp://evil:2375")


def test_linux_container_runs_docker_without_the_host_environment(monkeypatch, tmp_path):
    _seed_secret(monkeypatch)
    envs: list[tuple[str, dict | None]] = []

    def runner(argv, **kwargs):
        envs.append((argv[1], kwargs.get("env")))
        out = "127.0.0.1:49153\n" if argv[1] == "port" else ""
        return subprocess.CompletedProcess(argv, 0, out, "")

    monkeypatch.setattr("operon.environments.remote.wait_for_guest", lambda *a, **k: {"ok": True})
    p = lc.LinuxContainerProvider(runner=runner, root=tmp_path)
    p.image = "img"
    p.start()
    p.stop()
    assert envs
    for verb, env in envs:
        assert env is not None, verb
        assert SECRET_NAME not in env and "DOCKER_HOST" not in env, verb
    run_env = next(env for verb, env in envs if verb == "run")
    assert run_env is not None and run_env["OPERON_GUEST_TOKEN"] == p._token


def test_linux_container_interrupt_during_start_removes_the_container(monkeypatch, tmp_path):
    calls = []

    def runner(argv, **kwargs):
        calls.append(argv[1])
        return subprocess.CompletedProcess(argv, 0, "127.0.0.1:49153\n" if argv[1] == "port" else "", "")

    def interrupted(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr("operon.environments.remote.wait_for_guest", interrupted)
    p = lc.LinuxContainerProvider(runner=runner, root=tmp_path)
    p.image = "img"
    with pytest.raises(KeyboardInterrupt):
        p.start()
    assert "rm" in calls and p.container is None


def test_windows_sandbox_processes_use_launch_env_and_taskkill_has_a_timeout(monkeypatch, tmp_path):
    _seed_secret(monkeypatch)
    seen: list[tuple[str, dict]] = []

    def fake_run(argv, **kwargs):
        seen.append((argv[0], kwargs))
        return subprocess.CompletedProcess(argv, 0, "WindowsSandboxServer.exe" if argv[0] == "tasklist" else "", "")

    monkeypatch.setattr(ws.sys, "platform", "win32")
    monkeypatch.setattr(ws.shutil, "which", lambda name: name)
    monkeypatch.setattr(ws.subprocess, "run", fake_run)
    monkeypatch.setattr(ws, "wait_for_sandbox_gone", lambda *a, **k: True)
    assert ws.sandbox_running() is True
    p = ws.WindowsSandboxProvider(work_dir=tmp_path)
    p._started = True
    p.stop()
    assert {name for name, _ in seen} == {"tasklist", "taskkill"}
    for name, kwargs in seen:
        assert kwargs["env"] is not None and SECRET_NAME not in kwargs["env"], name
    kills = [kwargs for name, kwargs in seen if name == "taskkill"]
    assert kills and all(0 < k["timeout"] <= 60 for k in kills)


def test_a_hung_taskkill_does_not_stop_the_cleanup(monkeypatch, tmp_path):
    def fake_run(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

    monkeypatch.setattr(ws.sys, "platform", "win32")
    monkeypatch.setattr(ws.shutil, "which", lambda name: name)
    monkeypatch.setattr(ws.subprocess, "run", fake_run)
    monkeypatch.setattr(ws, "wait_for_sandbox_gone", lambda *a, **k: True)
    p = ws.WindowsSandboxProvider(work_dir=tmp_path)
    p._started = True
    p.stop()
    assert p._started is False


def test_windows_sandbox_opens_with_launch_env(monkeypatch, tmp_path):
    _seed_secret(monkeypatch)
    exe = tmp_path / "WindowsSandbox.exe"
    exe.write_text("")
    seen: dict = {}
    monkeypatch.setattr(ws, "sandbox_exe", lambda: exe)
    monkeypatch.setattr(ws.subprocess, "Popen", lambda argv, **kwargs: seen.update(kwargs))
    ws.WindowsSandboxProvider(work_dir=tmp_path)._open(tmp_path / "x.wsb")
    assert SECRET_NAME not in seen["env"]


def test_windows_sandbox_interrupt_during_start_closes_it(monkeypatch, tmp_path):
    monkeypatch.setattr(ws, "wait_for_sandbox_gone", lambda *a, **k: True)
    p = ws.WindowsSandboxProvider(work_dir=tmp_path)
    monkeypatch.setattr(p, "write_files", lambda: tmp_path / "x.wsb")
    monkeypatch.setattr(p, "_open", lambda wsb: None)

    def interrupted():
        raise KeyboardInterrupt

    monkeypatch.setattr(p, "wait_until_ready", interrupted)
    stopped = []
    monkeypatch.setattr(p, "stop", lambda: stopped.append(True))
    with pytest.raises(KeyboardInterrupt):
        p.start()
    assert stopped == [True]


# ── dockur: a reused token file is tightened ────────────────────


def test_a_reused_token_file_is_tightened_to_owner_only(tmp_path):
    storage = tmp_path / "storage"
    storage.mkdir()
    token = storage / dw.TOKEN_FILE
    token.write_text("existing-token\n")
    os.chmod(token, 0o644)
    p = dw.DockurWindowsProvider(runner=lambda *a, **k: None, root=tmp_path, work_dir=tmp_path / "work",
                                 kvm_path=str(tmp_path / "kvm"))
    p.storage = storage
    assert p._read_or_make_token() == "existing-token"
    if sys.platform != "win32":
        assert token.stat().st_mode & 0o077 == 0
