"""Shared setup for the eval-tool tests."""

from __future__ import annotations

import hashlib
import json
import socketserver
import tempfile
from pathlib import Path

import pytest

from evals import webgames


@pytest.fixture(autouse=True, scope="session")
def _fast_fixture_site_shutdown():
    """Stop the local fixture site in ~0.05 s instead of ~0.5 s.

    socketserver's serve_forever() notices shutdown() only between polls (default every 0.5 s), so every
    FixtureSite.stop() waited about half a second, once per test. The fix lives here, not in
    evals/fixture_site.py, because frozen seasons fingerprint the eval code and would refuse to run.
    """
    original = socketserver.BaseServer.serve_forever

    def serve_forever(self, poll_interval: float = 0.05) -> None:
        original(self, poll_interval)

    patch = pytest.MonkeyPatch()
    patch.setattr(socketserver.BaseServer, "serve_forever", serve_forever)
    yield
    patch.undo()


@pytest.fixture
def private_tmp(tmp_path: Path, monkeypatch) -> Path:
    """The system temp folder of a WebArena run, so a test can see what was left in it."""
    private = tmp_path / "private-tmp"
    private.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(private))
    return private


@pytest.fixture
def site_dir(tmp_path: Path, monkeypatch) -> Path:
    """A tiny built WebGames site with the made-up rows of test_webgames."""
    from tests.evals.test_webgames import ROWS, WORD_A

    monkeypatch.delenv("MAX_RUN_COST_USD", raising=False)  # importing the server loads this machine's .env
    site = tmp_path / "site"
    (site / "dist" / "assets").mkdir(parents=True)
    (site / "dist" / "index.html").write_text("<html>page</html>", encoding="utf-8")
    (site / "dist" / "assets" / "app.js").write_text(f"const p='{WORD_A}'", encoding="utf-8")
    (site / "dist" / "code.wasm").write_bytes(b"\0asm")
    body = "\n".join(json.dumps(r) for r in ROWS)
    (site / webgames.TASKS_NAME).write_bytes(body.encode())
    monkeypatch.setattr(webgames, "TASKS_SHA256", hashlib.sha256(body.encode()).hexdigest())
    return site


@pytest.fixture
def tasks_file(tmp_path: Path) -> Path:
    """The frozen task list of ``site_dir``'s rows."""
    from tests.evals.test_webgames import ROWS

    path = tmp_path / "tasks.json"
    path.write_text(json.dumps(webgames.frozen_document(ROWS)), encoding="utf-8")
    return path
