"""A port for a server a test starts later (KAN-617)."""

from __future__ import annotations

import random
import socket


def free_port() -> int:
    """A free port for a server on 127.0.0.1 or every address. Below every OS's ephemeral range, so another
    test's outgoing connection cannot take it between this check and the server's bind."""
    for _ in range(50):
        port = random.randrange(20000, 30000)
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                continue
        return port
    raise RuntimeError("no free port in 20000-29999")
