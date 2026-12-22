"""KAN-421: the desktop pause notice stays in the OS notification history, so it carries no secret."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from operon.agent import hitl
from operon.agent.loop import AgentLoop
from operon.core import vault

VAULT_VALUE = "hunter2-vault-value-XYZ"


async def _notice(monkeypatch: pytest.MonkeyPatch, message: str) -> str:
    """The text the OS notifier gets when a run pauses with ``message``."""
    sent: list[tuple[str, str]] = []
    for name in ("_notify_windows", "_notify_macos", "_notify_linux"):
        monkeypatch.setattr(hitl, name, lambda title, text: sent.append((title, text)))
    monkeypatch.setattr(hitl, "post_hitl_webhook", AsyncMock())
    monkeypatch.setattr(hitl, "start_escalation_timer", AsyncMock())
    loop = AgentLoop.__new__(AgentLoop)
    loop.run_store = SimpleNamespace(get_run=AsyncMock(return_value=None))
    loop._notify_person("run-1", intent="i", page_hint="p", message=message, url=None)
    assert [title for title, _ in sent] == ["Operon needs you"]
    return sent[0][1]


@pytest.mark.asyncio
async def test_a_stored_secret_is_masked_in_the_notice(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    vault.set_secret("bank", VAULT_VALUE)
    text = await _notice(monkeypatch, f"The page rejected {VAULT_VALUE}. Please sign in.")
    assert VAULT_VALUE not in text
    assert text.startswith("The page rejected ") and text.endswith("Please sign in.")


@pytest.mark.asyncio
async def test_a_secret_across_the_cut_leaves_no_fragment(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    vault.set_secret("bank", VAULT_VALUE)
    text = await _notice(monkeypatch, "x" * 109 + " " + VAULT_VALUE + " and more words after it")
    assert VAULT_VALUE[:4] not in text
    assert len(text) <= 120


@pytest.mark.asyncio
async def test_the_notice_text_is_withheld_when_a_stored_secret_is_unreadable(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    folder = vault.vault_dir()
    folder.mkdir(parents=True)
    (folder / "broken.secret").write_bytes(b"\xff\xfe\x80")
    text = await _notice(monkeypatch, "visible-message")
    assert "visible-message" not in text
    assert text.startswith("(withheld:")
