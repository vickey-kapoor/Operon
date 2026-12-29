"""A local fake of the Gemini ``generateContent`` endpoint with a fixed script, for the free checks (KAN-496, KAN-526).

It runs in OSWorld's Python too, so it imports only the standard library.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


def call(name: str, **args: Any) -> dict[str, Any]:
    return {"functionCall": {"name": name, "args": args}}


def wait() -> dict[str, Any]:
    return call("wait_5_seconds")


class Stub:
    """A local Gemini endpoint: request n gets part n of the script, and the last part again after that. ``fill`` may
    change a part using the request's text."""

    def __init__(self, script: list[dict[str, Any]],
                 fill: Callable[[dict[str, Any], str], dict[str, Any]] | None = None) -> None:
        self.script, self.requests = script, 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                part = outer.script[min(outer.requests, len(outer.script) - 1)]
                if fill:
                    part = fill(part, body.decode("utf-8", "replace"))
                outer.requests += 1
                data = json.dumps({
                    "candidates": [{"content": {"role": "model", "parts": [part]}, "finishReason": "STOP"}],
                    "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 10, "totalTokenCount": 110},
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args: Any) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()
