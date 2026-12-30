"""KAN-644: a PC's .env never reaches a test, in this process or in one a test starts.

``create_app()`` loads .env with ``override=True``, so a .env there replaced what ``tests/conftest.py`` had
set (switches, the fake key, a dollar limit) for every later test, on a PC and never in CI.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import operon
from operon.api.server import create_app

PC_SETTINGS = "OPERON_DONE_CHECK=on\nOPERON_MAX_TASK_USD=0\n"


def test_the_servers_env_file_does_not_reach_a_test(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / ".env").write_text(PC_SETTINGS)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPERON_MAX_TASK_USD", raising=False)

    create_app()

    assert os.environ["OPERON_DONE_CHECK"] == "off"
    assert "OPERON_MAX_TASK_USD" not in os.environ


def test_the_servers_env_file_does_not_reach_a_process_a_test_starts(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text(PC_SETTINGS)
    code = (
        "import os, operon.api.server\n"
        "print(os.environ['OPERON_DONE_CHECK'], os.environ.get('OPERON_MAX_TASK_USD'))"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(operon.__file__).resolve().parents[1])}
    env.pop("OPERON_MAX_TASK_USD", None)

    done = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=60)

    assert done.stdout.split() == ["off", "None"], done.stderr
