"""The live-server fixtures' shared check (KAN-286): a missing API is a skip locally and a failure in CI."""

from __future__ import annotations

import os
from collections.abc import Callable

import pytest
import requests

REQUIRE_SERVER_ENV = "OPERON_E2E_REQUIRE_SERVER"


def ensure_server(base_url: str, fetch: Callable[[], requests.Response]) -> requests.Response:
    """Return the /health response, or skip (fail when OPERON_E2E_REQUIRE_SERVER is set) if the API is down.

    CI's "Live server tests" job sets the switch, so a job that started no API cannot go green by skipping.
    """
    required = os.environ.get(REQUIRE_SERVER_ENV, "").strip().lower() in {"1", "true", "yes", "on"}
    unavailable = pytest.fail if required else pytest.skip
    try:
        resp = fetch()
    except requests.RequestException as exc:
        unavailable(f"Live server not reachable at {base_url}: {exc}")
    if resp.status_code != 200:
        unavailable(f"Live server not reachable at {base_url}: status={resp.status_code}")
    return resp
