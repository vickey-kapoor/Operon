"""KAN-441: ``operon guest --log-file`` is masked, since the host shows that file's tail."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import uvicorn

from operon.environments import guest


def test_the_guest_log_file_masks_prints_and_log_records(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("OPERON_GUEST_TOKEN", "test-token")
    key = "AIza" + "B" * 35  # built from pieces so no scan reads it as a key

    def fake_run(*_args: object, **_kwargs: object) -> None:
        print("printed", key)
        logging.getLogger("operon.environments.guest").warning("logged %s", key)

    monkeypatch.setattr(uvicorn, "run", fake_run)
    monkeypatch.setattr(guest, "build_guest_executor", lambda: None)
    monkeypatch.setattr(guest, "create_guest_app", lambda *_args: None)
    monkeypatch.setattr(sys, "stdout", sys.stdout)  # serve() replaces both: put them back afterwards
    monkeypatch.setattr(sys, "stderr", sys.stderr)
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])  # basicConfig(force=True) closes what it finds here
    level = root.level
    path = tmp_path / "guest.log"
    args = SimpleNamespace(
        log_file=str(path), token_file=None, ready_file=None, advertise=None, host="127.0.0.1", port=1
    )
    try:
        assert guest.serve(args) == 0
        log = sys.stdout
    finally:
        root.setLevel(level)
    log.close()
    text = path.read_text(encoding="utf-8")
    assert key not in text
    assert "printed [secret]" in text and "logged [secret]" in text
