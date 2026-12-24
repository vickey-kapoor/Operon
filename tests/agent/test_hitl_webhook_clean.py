"""KAN-103: the HITL webhook leaves the machine, so it carries no secret and its URL is never logged."""

from __future__ import annotations

import json
import logging
import re
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from operon.agent.hitl import post_hitl_webhook
from operon.core import vault

BEARER_VALUE = "abcd" + "efgh12345678"  # built from pieces so the secrets scan does not read it as a key
VAULT_VALUE = "hunter2-vault-value-XYZ"
ENV_KEY = "env-model-key-1234567890"
SHAPED_KEY = "sk-" + "a1b2c3d4e5f6g7h8i9j0k1l2"
HOOK = "https://hooks.example.com/services/T0/B0/webhooktokenvalue"


def _client(received: dict, ok: bool = True):
    response = MagicMock(is_success=ok, status_code=200 if ok else 500, text=f"bad {HOOK}")

    async def post(url, *, content, headers):
        received.update(json.loads(content))
        return response

    client = MagicMock()
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    client.post = post
    return client


@pytest.fixture
def secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    vault.set_secret("bank", VAULT_VALUE)
    monkeypatch.setenv("GEMINI_API_KEY", ENV_KEY)
    monkeypatch.setenv("HITL_WEBHOOK_URL", HOOK)


@pytest.mark.asyncio
async def test_payload_text_is_cleaned(secrets) -> None:
    received: dict = {}
    with patch("operon.agent.hitl.httpx.AsyncClient", return_value=_client(received)):
        await post_hitl_webhook(
            run_id="run-1",
            intent=f"log in with {VAULT_VALUE}",
            page_hint=f"saw {ENV_KEY}",
            message=f"typed {SHAPED_KEY} Authorization: Bearer {BEARER_VALUE}",
            url="https://bob:p4ssw0rd@example.com/x",
        )
    blob = json.dumps(received)
    for leak in (VAULT_VALUE, ENV_KEY, SHAPED_KEY, BEARER_VALUE, "p4ssw0rd"):
        assert leak not in blob
    assert received["run_id"] == "run-1"
    assert received["intent"].startswith("log in with")


@pytest.mark.asyncio
@pytest.mark.parametrize("ok", [True, False])
async def test_webhook_url_is_never_logged(secrets, caplog, ok) -> None:
    caplog.set_level(logging.DEBUG, logger="operon.agent.hitl")
    with patch("operon.agent.hitl.httpx.AsyncClient", return_value=_client({}, ok)):
        await post_hitl_webhook(run_id="r", intent="i", page_hint="p", message="m", url=None)
    assert "webhooktokenvalue" not in caplog.text
    assert re.search(r"(?<![\w.-])hooks\.example\.com(?![\w.-])", caplog.text)


@pytest.mark.asyncio
async def test_failed_post_does_not_log_the_url(secrets, caplog) -> None:
    client = _client({})
    client.post = AsyncMock(side_effect=RuntimeError(f"cannot reach {HOOK}"))
    with patch("operon.agent.hitl.httpx.AsyncClient", return_value=client):
        await post_hitl_webhook(run_id="r", intent="i", page_hint="p", message="m", url=None)
    assert "webhooktokenvalue" not in caplog.text


@pytest.mark.asyncio
async def test_a_secret_across_the_log_cut_off_leaves_no_fragment(secrets, caplog) -> None:
    received: dict = {}
    client = _client(received, ok=False)
    response = MagicMock(is_success=False, status_code=500, text="x" * 190 + VAULT_VALUE + " tail")

    async def post(url, *, content, headers):
        return response

    client.post = post
    with patch("operon.agent.hitl.httpx.AsyncClient", return_value=client), caplog.at_level(logging.WARNING):
        await post_hitl_webhook(run_id="r", intent="i", page_hint="p", message="m", url=None)
    assert "hunter2" not in caplog.text and VAULT_VALUE[:12] not in caplog.text


@pytest.mark.asyncio
async def test_the_vault_and_the_cleaning_run_off_the_event_loop(secrets, monkeypatch) -> None:
    import asyncio

    names: list[str] = []
    real = asyncio.to_thread

    async def recording(func, *args, **kwargs):
        names.append(getattr(func, "__name__", ""))
        return await real(func, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", recording)
    with patch("operon.agent.hitl.httpx.AsyncClient", return_value=_client({}, ok=False)):
        await post_hitl_webhook(run_id="r", intent="i", page_hint="p", message="m", url=None)
    assert "secret_needles" in names and "build_payload" in names and "masked_head" in names


@pytest.mark.asyncio
async def test_a_failure_message_is_cleaned_and_then_cut_short(secrets, caplog) -> None:
    client = _client({})

    async def post(url, *, content, headers):
        raise RuntimeError(f"{VAULT_VALUE} " + "x" * 1000)

    client.post = post
    with patch("operon.agent.hitl.httpx.AsyncClient", return_value=client), caplog.at_level(logging.WARNING):
        await post_hitl_webhook(run_id="r", intent="i", page_hint="p", message="m", url=None)
    line = next(r.getMessage() for r in caplog.records if "POST failed" in r.getMessage())
    assert "hunter2" not in line and len(line) < 260


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["reply", "exception"])
async def test_a_secret_longer_than_the_log_bound_is_not_logged_in_part(secrets, caplog, path) -> None:
    long_value = "Jm4" + "".join(f"{i:04d}" for i in range(1500))  # 6,003 characters, past the 4,096 bound
    vault.set_secret("long", long_value)
    text = "bad request: " + long_value
    client = _client({})

    async def post(url, *, content, headers):
        if path == "exception":
            raise RuntimeError(text)
        return MagicMock(is_success=False, status_code=500, text=text)

    client.post = post
    with patch("operon.agent.hitl.httpx.AsyncClient", return_value=client), caplog.at_level(logging.WARNING):
        await post_hitl_webhook(run_id="r", intent="i", page_hint="p", message="m", url=None)
    assert "bad request: [secret]" in caplog.text and long_value[:8] not in caplog.text
