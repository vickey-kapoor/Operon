"""A run id is checked before any run file is touched (KAN-391, code scanning: path expression)."""

from __future__ import annotations

import httpx
import pytest
from fastapi import HTTPException

from operon.api.dependencies import checked_run_id
from operon.api.runtime import loops
from operon.api.server import app

BAD_IDS = ["..", "a..b/c", "x.y", "a b", "a/b", "a\\b", "", "x" * 65, "%2e%2e"]


def test_a_plain_id_comes_back_unchanged() -> None:
    assert checked_run_id("run_01-AB") == "run_01-AB"


@pytest.mark.parametrize("bad", BAD_IDS)
def test_a_bad_id_is_refused_with_a_404(bad: str) -> None:
    with pytest.raises(HTTPException) as caught:
        checked_run_id(bad)
    assert caught.value.status_code == 404


@pytest.mark.parametrize("path", ["message", "approve", "stop"])
async def test_a_bad_id_never_reaches_the_run_store(monkeypatch, path: str) -> None:
    def boom(*args, **kwargs):
        raise AssertionError("the run store was reached with an unchecked id")

    monkeypatch.setattr(loops, "get_agent_loop", boom)
    monkeypatch.setattr(loops, "loop_for_run", boom)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8080") as client:
        response = await client.post(f"/app/api/runs/..%2Fx/{path}", json={"note": "hi"})
    assert response.status_code == 404
