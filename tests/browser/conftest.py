"""Shared fixtures for the real-browser tests (marker browser_e2e, run in CI's browser end-to-end job)."""

from __future__ import annotations

import functools
import threading
from collections.abc import Iterator
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.fixture(autouse=True)
def _the_browser_may_open_local_sites(monkeypatch: pytest.MonkeyPatch) -> None:
    """KAN-356: these tests serve their pages on 127.0.0.1, which the browser refuses by default."""
    monkeypatch.setenv("OPERON_BROWSER_ALLOW_PRIVATE", "true")


@pytest.fixture
def serve_dir(tmp_path: Path) -> Iterator[str]:
    """Serve ``tmp_path`` over local http (the executor refuses file: links, KAN-191).

    Yields the base URL, e.g. ``http://127.0.0.1:54321``.
    """
    handler = functools.partial(_QuietHandler, directory=str(tmp_path))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
