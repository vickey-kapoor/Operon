"""Helpers for the phone port's tests (KAN-557): a paired device and a client that looks like ``tailscale serve``."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from operon.api import ws_stream
from operon.api.remote import pairing
from operon.api.remote.app import create_remote_app
from operon.api.runtime import loops, tasks

LOGIN = "owner@example.com"
BASE = "https://pc.tail1234.ts.net"


def set_up_remote(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, loop=None) -> list[str]:
    """Turn remote tasks on with its state under ``tmp_path``; returns the scheduled run ids."""
    monkeypatch.setenv("OPERON_REMOTE", "on")
    monkeypatch.setenv("OPERON_REMOTE_USER", LOGIN)
    monkeypatch.setenv("OPERON_RUNTIME_ROOT", str(tmp_path / "runtime"))
    scheduled: list[str] = []
    monkeypatch.setattr(tasks, "schedule_auto_run", lambda _loop, run_id, _steps: scheduled.append(run_id))
    monkeypatch.setattr(ws_stream, "publish_event", lambda event: None)
    if loop is not None:
        monkeypatch.setattr(loops, "get_agent_loop", lambda: loop)
        monkeypatch.setattr(loops, "desktop_loop_holds_run", lambda run_id: False)
    return scheduled


def pair_device(name: str = "phone") -> str:
    code = pairing.create_code(name).code
    device = pairing.claim(code)
    assert device is not None
    return device.token


def client(token: str | None, *, login: str | None = LOGIN, base: str = BASE, app=None) -> httpx.AsyncClient:
    headers = {}
    if login is not None:
        headers["Tailscale-User-Login"] = login
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    transport = httpx.ASGITransport(app=app if app is not None else create_remote_app())
    return httpx.AsyncClient(transport=transport, base_url=base, headers=headers)
