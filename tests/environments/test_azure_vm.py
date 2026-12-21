"""KAN-80 part 2: the Azure VM provider (offline: az, ssh and the guest are fakes)."""

from __future__ import annotations

import json
import subprocess

import pytest

from operon.core.vault import secret_endpoint_ok
from operon.environments import azure_vm as av
from operon.environments import get_provider, provider_names
from operon.environments.azure_vm import AzureVmError, AzureVmProvider
from operon.environments.cli import list_environments
from operon.environments.remote import GuestUnavailableError, RemoteDesktopExecutor

IP = "20.30.40.50"


def _done(rc=0, out="", err=""):
    return subprocess.CompletedProcess([], rc, out, err)


class FakeProc:
    def __init__(self, argv):
        self.argv = argv
        self.returncode = None
        self.terminated = False
        self.killed = False

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = -15

    def kill(self):
        self.killed = True
        self.returncode = -9

    def wait(self, timeout=None):
        return self.returncode


class Fake:
    """Answers `az ...` and `ssh ...` argv lists and records every call."""

    def __init__(self, *, power=("VM starting", "VM running"), ip=IP, deallocate_rc=0, start_rc=0, ssh_rc=0,
                 initial_state="VM deallocated"):
        # The power state read before `az vm start` (not recorded in calls: see state_reads).
        self.initial_state = initial_state
        self.state_reads: list[dict] = []
        self.calls: list[list[str]] = []
        self.kwargs: list[dict] = []
        self.power = list(power)
        self.ip = ip
        self.deallocate_rc, self.start_rc, self.ssh_rc = deallocate_rc, start_rc, ssh_rc
        self.procs: list[FakeProc] = []
        self.sleeps: list[float] = []
        self.guest_calls: list[tuple] = []
        self.guest_error: BaseException | None = None

    def __call__(self, argv, **kwargs):
        if argv[0] == "az" and argv[1:3] == ["vm", "show"] and "powerState" in argv:
            self.state_reads.append(kwargs)
            return _done(0, self.initial_state + "\n")
        self.calls.append(list(argv))
        self.kwargs.append(kwargs)
        if argv[0] == "az":
            if argv[1:3] == ["account", "show"]:
                return _done(0)
            if argv[1:3] == ["vm", "start"]:
                return _done(self.start_rc, "", "quota exceeded" if self.start_rc else "")
            if argv[1:3] == ["vm", "show"]:
                state = self.power.pop(0) if len(self.power) > 1 else self.power[0]
                return _done(0, json.dumps({"power": state, "ip": self.ip}))
            if argv[1:3] == ["vm", "deallocate"]:
                return _done(self.deallocate_rc, "", "denied" if self.deallocate_rc else "")
        if argv[0] == "ssh":
            return _done(self.ssh_rc, "", "Host key verification failed." if self.ssh_rc else "")
        raise AssertionError(argv)

    def popen(self, argv, **kwargs):
        self.calls.append(list(argv))
        self.kwargs.append(kwargs)
        proc = FakeProc(list(argv))
        self.procs.append(proc)
        return proc

    def wait_guest(self, endpoint, token, *, timeout_s, interval_s):
        self.guest_calls.append((endpoint, token, timeout_s))
        if self.guest_error is not None:
            raise self.guest_error
        return {"ok": True}

    def verbs(self):
        return [" ".join(c[:3]) if c[0] == "az" else c[0] for c in self.calls]


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    known = tmp_path / "known_hosts"
    known.write_text("operon-desktop ssh-ed25519 AAAA\n")
    for name, value in {
        "OPERON_AZURE_VM_NAME": "operon-desktop",
        "OPERON_AZURE_RESOURCE_GROUP": "operon-bench",
        "OPERON_AZURE_SSH_USER": "operon",
        "OPERON_AZURE_SSH_KNOWN_HOSTS": str(known),
        "OPERON_AZURE_LOCAL_PORT": "0",
    }.items():
        monkeypatch.setenv(name, value)
    return known


def make(fake, **kw):
    return AzureVmProvider(
        runner=fake, popen=fake.popen, wait_guest=fake.wait_guest, sleep=fake.sleeps.append,
        which=lambda name: name, port_picker=lambda: 49321, **kw,
    )


# ── registry, check, envs ───────────────────────────────────────

def test_registered_and_not_run_on_host(cfg):
    assert "azure-vm" in provider_names()
    provider = get_provider("azure-vm")
    assert provider.name == "azure-vm" and provider.runs_on_host is False and provider.platform() == "windows"
    assert "billed" in provider.summary


def test_check_ok_has_no_side_effects(cfg):
    fake = Fake()
    check = make(fake).check()
    assert check.ok, check.problems
    assert fake.calls == [["az", "account", "show", "--output", "none"]]


def test_check_reports_every_missing_piece(monkeypatch):
    for name in ("OPERON_AZURE_VM_NAME", "OPERON_AZURE_RESOURCE_GROUP", "OPERON_AZURE_SSH_USER",
                 "OPERON_AZURE_SSH_KNOWN_HOSTS"):
        monkeypatch.delenv(name, raising=False)
    fake = Fake()
    provider = AzureVmProvider(runner=fake, which=lambda name: None)
    check = provider.check()
    text = " ".join(check.problems)
    assert not check.ok
    for needle in ("OPERON_AZURE_VM_NAME", "OPERON_AZURE_RESOURCE_GROUP", "OPERON_AZURE_SSH_USER",
                   "KNOWN_HOSTS", "Azure CLI (az) is not installed", "ssh is not installed"):
        assert needle in text
    assert fake.calls == []


def test_check_not_logged_in(cfg):
    class NotLoggedIn(Fake):
        def __call__(self, argv, **kwargs):
            return _done(1) if argv[1:3] == ["account", "show"] else super().__call__(argv, **kwargs)

    check = make(NotLoggedIn()).check()
    assert not check.ok and any("az login" in p for p in check.problems)


def test_check_refuses_a_name_that_could_be_an_option(cfg, monkeypatch):
    monkeypatch.setenv("OPERON_AZURE_SSH_USER", "-oProxyCommand=evil")
    assert not make(Fake()).check().ok


def test_envs_listing_shows_azure_vm(cfg, capsys, monkeypatch):
    monkeypatch.setattr(av.shutil, "which", lambda name: None)
    monkeypatch.setattr("operon.environments.cli.provider_names", lambda: [name for name in provider_names() if name in ("live", "azure-vm")])
    list_environments()
    out = capsys.readouterr().out
    assert "azure-vm" in out and "not ready" in out


# ── start ───────────────────────────────────────────────────────

def test_start_runs_exact_commands_in_order(cfg):
    fake = Fake()
    provider = make(fake)
    provider.start()
    known = str(cfg)
    ssh_opts = [
        "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "UserKnownHostsFile=" + av.ssh_option_path(known),
        "-o", "HostKeyAlias=operon-desktop", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15",
    ]
    assert fake.calls[0] == ["az", "vm", "start", "-g", "operon-bench", "-n", "operon-desktop", "--no-wait"]
    shows = [c for c in fake.calls if c[1:3] == ["vm", "show"]]
    assert len(shows) == 2 and fake.sleeps == [5.0]
    assert shows[0] == ["az", "vm", "show", "-d", "-g", "operon-bench", "-n", "operon-desktop", "--query",
                        "{power:powerState,ip:publicIps}", "--output", "json"]
    guest_cmd = next(c for c in fake.calls if c[0] == "ssh" and c[-1] == av.REMOTE_START_COMMAND)
    assert guest_cmd == ["ssh", *ssh_opts, f"operon@{IP}", av.REMOTE_START_COMMAND]
    assert fake.procs[0].argv == [
        "ssh", *ssh_opts, "-o", "ExitOnForwardFailure=yes", "-N",
        "-L", "127.0.0.1:49321:127.0.0.1:8765", f"operon@{IP}",
    ]
    assert fake.guest_calls[0][0] == "http://127.0.0.1:49321"


def test_every_subprocess_is_an_argv_list_with_launch_env_and_no_shell(cfg, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    fake = Fake()
    provider = make(fake)
    provider.start()
    provider.stop()
    assert fake.calls
    for argv, kwargs in zip(fake.calls, fake.kwargs, strict=True):
        assert isinstance(argv, list) and all(isinstance(a, str) for a in argv)
        assert not kwargs.get("shell")
        assert "GEMINI_API_KEY" not in (kwargs["env"] or {"x": 1})
        assert kwargs["env"] is not None


def test_host_key_checking_is_never_off_and_the_forward_is_loopback_only(cfg):
    fake = Fake()
    make(fake).start()
    ssh_calls = [c for c in fake.calls if c[0] == "ssh"]
    assert len(ssh_calls) == 2
    for call in ssh_calls:
        joined = " ".join(call)
        assert "StrictHostKeyChecking=yes" in joined
        assert "StrictHostKeyChecking=no" not in joined and "accept-new" not in joined
        assert "UserKnownHostsFile=/dev/null" not in joined
    tunnel = ssh_calls[1]
    forward = tunnel[tunnel.index("-L") + 1]
    assert forward.startswith("127.0.0.1:") and ":127.0.0.1:" in forward


def test_the_token_is_only_on_stdin_never_in_argv_or_logs(cfg, caplog):
    fake = Fake()
    provider = make(fake)
    with caplog.at_level("DEBUG"):
        provider.start()
    token = provider._token
    assert token
    for argv in fake.calls:
        assert all(token not in part for part in argv)
    token_call = next(k for c, k in zip(fake.calls, fake.kwargs, strict=True) if c[-1] == av.REMOTE_START_COMMAND)
    assert token_call["input"] == token
    assert token not in caplog.text
    assert token == fake.guest_calls[0][1]


def test_token_is_scrubbed_from_a_failed_ssh_error(cfg):
    class Echo(Fake):
        def __call__(self, argv, **kwargs):
            if argv[0] == "ssh" and argv[-1] == av.REMOTE_START_COMMAND:
                self.calls.append(list(argv))
                self.kwargs.append(kwargs)
                return _done(255, "", f"bad input {kwargs['input']}")
            return super().__call__(argv, **kwargs)

    fake = Echo()
    provider = make(fake)
    with pytest.raises(AzureVmError) as err:
        provider.start()
    assert "***" in str(err.value)
    assert fake.calls[-1] == ["az", "vm", "deallocate", "-g", "operon-bench", "-n", "operon-desktop"]


def test_the_remote_command_has_no_token_and_no_dollar():
    assert "$" not in av.REMOTE_START_COMMAND
    assert "ReadToEnd" in av.REMOTE_START_COMMAND and "schtasks /run /tn OperonGuest" in av.REMOTE_START_COMMAND


def test_waiting_for_the_vm_is_bounded(cfg, monkeypatch):
    monkeypatch.setenv("OPERON_AZURE_START_TIMEOUT", "30")
    fake = Fake(power=("VM starting",))
    clock = {"t": 0.0}

    def sleep(seconds):
        clock["t"] += seconds

    monkeypatch.setattr(av.time, "monotonic", lambda: clock["t"])
    provider = AzureVmProvider(runner=fake, popen=fake.popen, wait_guest=fake.wait_guest, sleep=sleep,
                               which=lambda n: n, port_picker=lambda: 1)
    with pytest.raises(AzureVmError, match="not running within 30s"):
        provider.start()
    assert clock["t"] <= 35
    assert fake.calls[-1][1:3] == ["vm", "deallocate"]
    assert fake.procs == []


def test_every_az_and_ssh_call_has_a_timeout(cfg):
    fake = Fake()
    provider = make(fake)
    provider.start()
    provider.stop()
    for kwargs in fake.kwargs:
        if "input" in kwargs or "capture_output" in kwargs:
            assert 0 < kwargs["timeout"] <= 900


def test_a_failed_az_start_still_deallocates(cfg):
    fake = Fake(start_rc=1)
    with pytest.raises(AzureVmError, match="az vm start failed"):
        make(fake).start()
    assert fake.verbs() == ["az vm start", "az vm deallocate"]


def test_failed_guest_start_deallocates_and_closes_the_tunnel_of_a_later_failure(cfg, monkeypatch):
    fake = Fake()
    fake.guest_error = GuestUnavailableError("never came up")
    clock = {"t": 0.0}
    monkeypatch.setattr(av.time, "monotonic", lambda: clock["t"])
    provider = AzureVmProvider(
        runner=fake, popen=fake.popen, wait_guest=fake.wait_guest,
        sleep=lambda s: clock.__setitem__("t", clock["t"] + s), which=lambda n: n, port_picker=lambda: 49321,
    )
    with pytest.raises(AzureVmError, match="did not answer within"):
        provider.start()
    assert fake.procs[0].terminated
    assert fake.calls[-1][1:3] == ["vm", "deallocate"]


def test_tunnel_that_exits_early_fails_the_start(cfg):
    fake = Fake()

    def popen(argv, **kwargs):
        proc = fake.popen(argv, **kwargs)
        proc.returncode = 255
        return proc

    provider = AzureVmProvider(runner=fake, popen=popen, wait_guest=fake.wait_guest, sleep=fake.sleeps.append,
                               which=lambda n: n, port_picker=lambda: 49321)
    with pytest.raises(AzureVmError, match="tunnel closed"):
        provider.start()
    assert fake.calls[-1][1:3] == ["vm", "deallocate"]


def test_cancel_during_start_kills_ssh_and_deallocates(cfg):
    fake = Fake()
    fake.guest_error = KeyboardInterrupt()
    provider = make(fake)
    with pytest.raises(KeyboardInterrupt):
        provider.start()
    assert fake.procs[0].terminated
    assert fake.calls[-1][1:3] == ["vm", "deallocate"]


def test_a_stuck_ssh_is_killed_after_terminate(cfg):
    fake = Fake()
    provider = make(fake)
    provider.start()
    proc = fake.procs[0]
    waits = []

    def wait(timeout=None):
        waits.append(timeout)
        if not proc.killed:
            raise subprocess.TimeoutExpired("ssh", timeout)

    proc.wait = wait
    proc.terminate = lambda: None
    provider.stop()
    assert proc.killed and waits == [5, 5]


def test_a_failed_start_and_a_failed_deallocate_both_surface(cfg):
    fake = Fake(start_rc=1, deallocate_rc=1)
    with pytest.raises(AzureVmError) as err:
        make(fake).start()
    assert "az vm start failed" in str(err.value) and "DEALLOCATE FAILED" in str(err.value)


# ── stop ────────────────────────────────────────────────────────

def test_stop_closes_the_tunnel_then_deallocates(cfg):
    fake = Fake()
    provider = make(fake)
    provider.start()
    order = []
    proc = fake.procs[0]
    original = proc.terminate
    proc.terminate = lambda: (order.append("tunnel"), original())[1]
    inner = fake.__call__

    def tracking(argv, **kwargs):
        if argv[1:3] == ["vm", "deallocate"]:
            order.append("deallocate")
        return inner(argv, **kwargs)

    provider._run = tracking
    provider.stop()
    assert order == ["tunnel", "deallocate"]
    assert fake.calls[-1] == ["az", "vm", "deallocate", "-g", "operon-bench", "-n", "operon-desktop"]


def test_stop_is_idempotent_and_safe_before_start(cfg):
    fake = Fake()
    provider = make(fake)
    provider.stop()
    assert fake.calls == []
    provider.start()
    provider.stop()
    provider.stop()
    assert [v for v in fake.verbs() if v == "az vm deallocate"] == ["az vm deallocate"]


def test_a_failed_deallocate_is_loud_and_can_be_retried(cfg):
    fake = Fake(deallocate_rc=1)
    provider = make(fake)
    provider.start()
    with pytest.raises(AzureVmError, match="DEALLOCATE FAILED.*may still be billing.*az vm deallocate"):
        provider.stop()
    fake.deallocate_rc = 0
    provider.stop()
    assert [v for v in fake.verbs() if v == "az vm deallocate"] == ["az vm deallocate"] * 2
    provider.stop()
    assert [v for v in fake.verbs() if v == "az vm deallocate"] == ["az vm deallocate"] * 2


def test_a_deallocate_timeout_is_loud(cfg):
    class Hang(Fake):
        def __call__(self, argv, **kwargs):
            if argv[1:3] == ["vm", "deallocate"]:
                raise subprocess.TimeoutExpired(argv, kwargs["timeout"])
            return super().__call__(argv, **kwargs)

    provider = make(Hang())
    provider.start()
    with pytest.raises(AzureVmError, match="DEALLOCATE FAILED"):
        provider.stop()


def test_start_twice_is_a_noop(cfg):
    fake = Fake()
    provider = make(fake)
    provider.start()
    count = len(fake.calls)
    provider.start()
    assert len(fake.calls) == count


# ── the executor and the secret rule ────────────────────────────

def test_executor_gets_the_tunnelled_loopback_url_and_secrets_may_go_there(cfg):
    fake = Fake()
    provider = make(fake)
    with pytest.raises(RuntimeError, match="start"):
        provider.build_executor()
    provider.start()
    executor = provider.build_executor()
    assert isinstance(executor, RemoteDesktopExecutor)
    assert executor.base_url == "http://127.0.0.1:49321"
    assert secret_endpoint_ok(executor.base_url, executor._trusted_host)
    assert executor._trusted_host is None
    # The VM's public address is never a secret target.
    assert not secret_endpoint_ok(f"http://{IP}:8765", executor._trusted_host)


def test_local_port_setting_is_used_when_not_zero(cfg, monkeypatch):
    monkeypatch.setenv("OPERON_AZURE_LOCAL_PORT", "50123")
    fake = Fake()
    make(fake).start()
    assert "127.0.0.1:50123:127.0.0.1:8765" in fake.procs[0].argv


def test_a_non_ip_address_from_az_is_refused(cfg):
    fake = Fake(ip="evil.example.com")
    with pytest.raises(AzureVmError, match="not an IP"):
        make(fake).start()
    assert fake.calls[-1][1:3] == ["vm", "deallocate"]


def test_start_refuses_without_configuration_and_never_calls_az(monkeypatch):
    monkeypatch.delenv("OPERON_AZURE_VM_NAME", raising=False)
    fake = Fake()
    with pytest.raises(AzureVmError, match="OPERON_AZURE_VM_NAME"):
        make(fake).start()
    assert fake.calls == []


def test_free_local_port_is_a_loopback_port():
    assert 0 < av.free_local_port() < 65536


# ── KAN-80 follow-up: only deallocate what Operon started; az.cmd; stderr ─────

def test_a_vm_that_was_already_running_is_left_running(cfg, caplog):
    fake = Fake(initial_state="VM running", power=("VM running",))
    provider = make(fake)
    with caplog.at_level("INFO"):
        provider.start()
        provider.stop()
    assert "vm start" not in " ".join(fake.verbs()) and "az vm deallocate" not in fake.verbs()
    assert len(fake.state_reads) == 1
    assert any("already running" in r.getMessage() for r in caplog.records)


def test_a_vm_that_was_stopped_is_started_and_deallocated(cfg):
    fake = Fake(initial_state="VM deallocated")
    provider = make(fake)
    provider.start()
    provider.stop()
    assert "az vm start" in fake.verbs() and "az vm deallocate" in fake.verbs()


def test_an_unreadable_power_state_fails_closed(cfg):
    """Deliberate change (verifier on #508): an unreadable state used to mean "Operon started it" and so
    a deallocate. It might be someone else's running VM, so now nothing is started or deallocated."""

    class Unreadable(Fake):
        def __call__(self, argv, **kwargs):
            if argv[0] == "az" and "powerState" in argv:
                return _done(1, "", "boom")
            return super().__call__(argv, **kwargs)

    fake = Unreadable()
    provider = make(fake)
    with pytest.raises(AzureVmError, match="could not read the power state"):
        provider.start()
    provider.stop()
    assert "az vm start" not in fake.verbs() and "az vm deallocate" not in fake.verbs()


def test_a_failed_start_on_an_already_running_vm_does_not_deallocate_it(cfg):
    fake = Fake(initial_state="VM running", power=("VM running",), ssh_rc=1)
    with pytest.raises(AzureVmError, match="could not start the guest"):
        make(fake).start()
    assert "az vm deallocate" not in fake.verbs()


def test_az_and_ssh_run_by_the_path_which_returns(cfg):
    """On Windows az is az.cmd; CreateProcess adds only .exe, so the full path must be run."""
    paths = {"az": r"C:\Program Files\Azure CLI\wbin\az.cmd", "ssh": r"C:\Windows\System32\OpenSSH\ssh.exe"}

    class PathFake(Fake):
        def __call__(self, argv, **kwargs):
            base = {v: k for k, v in paths.items()}[argv[0]]
            return super().__call__([base, *argv[1:]], **kwargs)

        def popen(self, argv, **kwargs):
            self.popen_argv0 = argv[0]
            return super().popen([ "ssh", *argv[1:]], **kwargs)

    fake = PathFake()
    provider = AzureVmProvider(
        runner=fake, popen=fake.popen, wait_guest=fake.wait_guest, sleep=fake.sleeps.append,
        which=lambda name: paths.get(name), port_picker=lambda: 49321,
    )
    assert provider.check().ok
    provider.start()
    provider.stop()
    assert fake.popen_argv0 == paths["ssh"]
    assert provider.tunnel_argv(IP, 1)[0] == paths["ssh"]


def test_a_bare_name_is_used_when_which_finds_nothing(cfg):
    provider = AzureVmProvider(runner=Fake(), which=lambda name: None)
    assert provider.tunnel_argv(IP, 1)[0] == "ssh"


def test_a_failed_deallocate_reaches_stderr_and_the_error_log(cfg, capsys, caplog):
    fake = Fake(deallocate_rc=1)
    provider = make(fake)
    provider.start()
    with caplog.at_level("ERROR"), pytest.raises(AzureVmError):
        provider.stop()
    assert "DEALLOCATE FAILED" in capsys.readouterr().err
    assert any(r.levelname == "ERROR" and "DEALLOCATE FAILED" in r.getMessage() for r in caplog.records)


def test_known_hosts_path_with_a_space_is_quoted_for_ssh():
    assert av.ssh_option_path("C:\\Users\\First Last\\kh") == '"C:\\\\Users\\\\First Last\\\\kh"'
    assert av.ssh_option_path('a "b"') == '"a \\"b\\""'


def test_ssh_options_quote_a_known_hosts_path_with_a_space(cfg, tmp_path, monkeypatch):
    spaced = tmp_path / "First Last" / "known_hosts"
    spaced.parent.mkdir()
    spaced.write_text("operon-desktop ssh-ed25519 AAAA\n")
    monkeypatch.setenv("OPERON_AZURE_SSH_KNOWN_HOSTS", str(spaced))
    options = make(Fake())._ssh_options()
    value = options[options.index(next(o for o in options if o.startswith("UserKnownHostsFile=")))]
    assert value == "UserKnownHostsFile=" + av.ssh_option_path(str(spaced))
    assert value.startswith('UserKnownHostsFile="') and value.endswith('"')


def test_the_guest_task_is_ended_before_it_is_run_so_a_new_token_is_read():
    command = av.REMOTE_START_COMMAND
    assert "schtasks /end /tn OperonGuest" in command
    assert command.index("schtasks /end") < command.index("schtasks /run")
    assert command.index("Set-Content") < command.index("schtasks /end")  # token written, then restart
    assert "$" not in command


def test_a_windows_backslash_path_is_escaped_in_the_ssh_option():
    option = "UserKnownHostsFile=" + av.ssh_option_path("C:\\a b\\known_hosts")
    assert option == 'UserKnownHostsFile="C:\\\\a b\\\\known_hosts"'
    assert option == r'UserKnownHostsFile="C:\\a b\\known_hosts"'


@pytest.mark.parametrize("state", ["VM starting", "VM stopping", "VM deallocating"])
def test_a_vm_in_a_transitional_state_is_never_taken_over_or_deallocated(cfg, state):
    fake = Fake(initial_state=state)
    provider = make(fake)
    with pytest.raises(AzureVmError, match="transitional state"):
        provider.start()
    assert fake.verbs() == []  # no az vm start, no deallocate: not Operon's machine
    provider.stop()
    assert fake.verbs() == []


@pytest.mark.parametrize("state", ["VM stopped", "VM deallocated"])
def test_a_stopped_vm_is_started_by_operon(cfg, state):
    fake = Fake(initial_state=state)
    make(fake).start()
    assert fake.verbs()[0] == "az vm start"


def test_a_second_start_after_a_failed_deallocate_retries_it_before_reading_the_power_state(cfg):
    """A failed start whose cleanup deallocate was denied still owes that deallocate: the VM it started
    now reads as running, and a second start() must not mistake it for someone else's."""
    fake = Fake(ssh_rc=1, deallocate_rc=1)
    provider = make(fake)
    with pytest.raises(AzureVmError):
        provider.start()
    assert fake.verbs().count("az vm deallocate") == 1
    fake.deallocate_rc, fake.ssh_rc = 0, 0
    fake.initial_state = "VM running"  # what Azure now says about the VM Operon itself started
    provider.start()
    assert fake.verbs().count("az vm deallocate") == 2  # the owed deallocate ran first


def test_a_second_start_that_cannot_retire_the_old_vm_refuses(cfg):
    fake = Fake(ssh_rc=1, deallocate_rc=1)
    provider = make(fake)
    with pytest.raises(AzureVmError):
        provider.start()
    with pytest.raises(AzureVmError, match="DEALLOCATE FAILED"):
        provider.start()
    assert fake.verbs().count("az vm start") == 1  # no second boot on top of a VM that may still bill
