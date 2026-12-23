"""KAN-257: a typed secret value never reaches a run's operon.log."""

from __future__ import annotations

import logging
from pathlib import Path

from evals import harness
from evals.harness import run_scenario
from operon.core import run_logging, secret_text, vault
from tests.secrets.test_leak import _scenario, _TypingExecutor

TYPED_VALUE = "-".join(["alpha", "bravo", "charlie"])  # the stored value the run types; it must stay out of operon.log


async def test_the_value_never_reaches_operon_log(vault_dir, tmp_path, monkeypatch) -> None:
    vault.set_secret("pw", TYPED_VALUE)
    monkeypatch.setenv("OPERON_TRACE", "1")
    monkeypatch.setattr(harness, "FakeExecutor", _TypingExecutor)
    logging.getLogger("operon").setLevel(logging.DEBUG)
    root = tmp_path / "run"

    result = await run_scenario(_scenario({"OPERON_SECRETS": "on", "OPERON_TRACE": "1"}), root=root)

    assert result.status == "succeeded", result.summary()
    logs = list(root.rglob(run_logging.LOG_FILE_NAME))
    assert logs, "the run wrote no operon.log"
    text = "\n".join(p.read_text(encoding="utf-8") for p in logs)
    assert "[TRACE]" in text and "{{secret:pw}}" in text  # the placeholder is what was logged
    assert TYPED_VALUE not in text


async def test_a_value_a_log_call_carries_is_masked_in_the_file(vault_dir, tmp_path, monkeypatch) -> None:
    vault.set_secret("pw", TYPED_VALUE)
    monkeypatch.setenv("OPERON_SECRETS", "on")
    run_dir = tmp_path / "r1"
    run_dir.mkdir()
    logging.getLogger("operon").setLevel(logging.INFO)

    with run_logging.run_log_scope("r1-run", run_dir):
        logging.getLogger("operon.test").warning("typed %s into the field", TYPED_VALUE)

    text = (run_dir / run_logging.LOG_FILE_NAME).read_text(encoding="utf-8")
    assert "typed " in text and TYPED_VALUE not in text


async def test_an_unreadable_vault_withholds_the_line(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("OPERON_SECRETS", "on")

    reads: list[bool] = []

    def boom(*, strict: bool = False) -> list[str]:
        reads.append(strict)
        raise OSError("vault locked")

    monkeypatch.setattr(vault, "list_secrets", boom)
    # KAN-465: every empty store looks the same to the shared masker, so one an earlier test left would never read this one.
    monkeypatch.setattr(secret_text, "_MASKER", secret_text.Masker())
    run_dir = tmp_path / "r2"
    run_dir.mkdir()
    logging.getLogger("operon").setLevel(logging.INFO)

    with run_logging.run_log_scope("r2-run", run_dir):
        logging.getLogger("operon.test").warning("anything at all")

    assert reads, "the broken store was never read"
    assert "anything at all" not in (run_dir / run_logging.LOG_FILE_NAME).read_text(encoding="utf-8")
