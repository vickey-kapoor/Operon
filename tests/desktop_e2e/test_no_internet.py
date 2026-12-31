"""KAN-484: the Linux desktop container with no internet, proved inside the real container.

A later benchmark shows this desktop harmful web pages. So from inside it the host's own page
server must answer, and everything outside must be blocked, while Operon can still drive it.

Opt in: ``pytest tests/desktop_e2e -m desktop_container -o addopts=""``. Needs Docker on a Linux host.
"""

from __future__ import annotations

import os
import platform
import secrets
import shlex
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from operon.environments.linux_container import LinuxContainerProvider

from .helpers import sh
from .test_held_key_click import (  # noqa: F401
    _claude_click,
    _run_claude_calls,
    _selection,
    item_points,
)

pytestmark = pytest.mark.desktop_container

# One client for the host's page server and for the outside, so "blocked" cannot come from the client.
# It prints CONNECTED or REACHED when it got through, and BLOCKED only on a network error.
PROBE = """
import socket, sys

def tcp(host, port):
    with socket.create_connection((host, int(port)), timeout=3) as conn:
        print("CONNECTED", flush=True)
        conn.sendall(b"GET / HTTP/1.0\\r\\n\\r\\n")
        data = b""
        while chunk := conn.recv(4096):
            data += chunk
    print(data.decode(errors="replace"))

def dns(name, port):
    print("REACHED", socket.getaddrinfo(name, int(port))[0][4][0])

try:
    {"tcp": tcp, "dns": dns}[sys.argv[1]](sys.argv[2], sys.argv[3])
except OSError as exc:
    print("BLOCKED", type(exc).__name__, exc)
"""


def probe(provider, kind: str, host: str, port: int) -> str:
    done = sh(provider, f"RES_OPTIONS='timeout:2 attempts:1' python3 -c {shlex.quote(PROBE)} {kind} {host} {port}")
    assert done.returncode == 0, done.stderr
    return done.stdout


def _exists(*args: str) -> bool:
    return subprocess.run(["docker", *args], capture_output=True, timeout=30, check=False).returncode == 0


def _assert_gone(container: str) -> None:
    assert not _exists("container", "inspect", container)
    assert not _exists("network", "inspect", f"{container}-net")


def _new_provider() -> LinuxContainerProvider:
    # In CI a missing desktop is a failure, never a quiet skip.
    unavailable = pytest.fail if os.environ.get("OPERON_E2E_REQUIRE_DESKTOP") else pytest.skip
    if platform.system() != "Linux":
        pytest.skip("a desktop with no internet needs a Linux host")
    if shutil.which("docker") is None:
        unavailable("Docker is not installed")
    provider = LinuxContainerProvider(no_internet=True)
    check = provider.check()
    if not check.ok:
        unavailable("linux-container not ready: " + " ".join(check.problems))
    return provider


@pytest.fixture(scope="module")
def desktop():
    """This module's own container, with no internet (it replaces the shared ``desktop`` here)."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("OPERON_DESKTOP_PLATFORM", "linux")
        provider = _new_provider()
        provider.start()
        try:
            yield provider
        finally:
            provider.stop()


@pytest.fixture
def page_server(desktop):
    token = secrets.token_hex(16)

    class Page(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(token.encode())

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer((desktop.gateway, 0), Page)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1], token
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_the_container_reaches_the_hosts_page_server(desktop, page_server):
    port, token = page_server
    answer = probe(desktop, "tcp", desktop.gateway, port)
    assert answer.startswith("CONNECTED") and token in answer
    assert probe(desktop, "dns", "localhost", 80).startswith("REACHED")


@pytest.mark.parametrize("kind, host, port", [
    ("tcp", "1.1.1.1", 443),
    ("tcp", "169.254.169.254", 80),  # cloud metadata
    ("dns", "example.com", 80),
])
def test_the_outside_is_blocked(desktop, kind, host, port):
    answer = probe(desktop, kind, host, port)
    assert answer.startswith("BLOCKED "), answer


def test_no_port_is_published(desktop):
    done = subprocess.run(["docker", "port", desktop.container], capture_output=True, text=True,
                          timeout=30, check=False)
    assert done.returncode == 0 and done.stdout.strip() == ""


def test_the_desktop_still_takes_clicks(desktop, item_points):  # noqa: F811
    """A click, then a shift-click, in a real window; the app writes down what got selected."""
    first = _run_claude_calls(desktop, [_claude_click(item_points[1])])
    assert first.success, first.detail
    shifted = _run_claude_calls(desktop, [_claude_click(item_points[4], text="shift")])
    assert shifted.success, shifted.detail
    assert _selection(desktop) == "1,2,3,4"


def test_stop_leaves_no_container_and_no_network(desktop):  # desktop: only for its skip rule and image
    provider = _new_provider()
    provider.start()
    name = provider.container
    try:
        assert _exists("container", "inspect", name) and _exists("network", "inspect", f"{name}-net")
    finally:
        provider.stop()
    _assert_gone(name)


def test_a_failed_start_leaves_no_container_and_no_network(desktop, monkeypatch):
    provider = _new_provider()
    seen = []

    def never(*args, **kwargs):
        seen.append(provider.container)
        assert _exists("network", "inspect", f"{provider.container}-net")
        raise RuntimeError("guest did not answer")

    monkeypatch.setattr("operon.environments.remote.wait_for_guest", never)
    with pytest.raises(RuntimeError, match="guest did not answer"):
        provider.start()
    _assert_gone(seen[0])
