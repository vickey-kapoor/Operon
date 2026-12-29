"""KAN-557: ``operon remote pair | list | remove``."""

from __future__ import annotations

import re

import pytest

from operon import cli
from operon.api.remote import pairing


@pytest.fixture(autouse=True)
def _state(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setenv("OPERON_RUNTIME_ROOT", str(tmp_path))
    monkeypatch.setenv("OPERON_REMOTE", "on")
    monkeypatch.setattr(cli, "_load_env", lambda: None)


def test_pair_list_remove(capsys) -> None:
    assert cli.main(["remote", "pair", "--name", "my phone"]) == 0
    code = re.search(r"\b[A-Z2-9]{4}-[A-Z2-9]{4}\b", capsys.readouterr().out).group()
    assert pairing.claim(code) is not None
    assert cli.main(["remote", "list"]) == 0
    assert "my phone" in capsys.readouterr().out
    assert cli.main(["remote", "remove", "my phone"]) == 0
    assert pairing.list_devices() == []
    assert cli.main(["remote", "remove", "my phone"]) == 1


def test_remove_all(capsys) -> None:
    pairing.claim(pairing.create_code(None).code)
    pairing.claim(pairing.create_code(None).code)
    assert [d["name"] for d in pairing.list_devices()] == ["phone", "phone-2"]
    waiting = pairing.create_code("tablet").code
    assert cli.main(["remote", "remove", "--all"]) == 0
    assert pairing.list_devices() == [] and pairing.claim(waiting) is None


@pytest.mark.parametrize("argv", [["remove"], ["remove", "a", "--all"]])
def test_remove_needs_one_of_a_name_or_all(argv) -> None:
    assert cli.main(["remote", *argv]) == 2


def test_no_pairing_when_off(monkeypatch, capsys) -> None:
    monkeypatch.setenv("OPERON_REMOTE", "off")
    assert cli.main(["remote", "pair"]) == 1
    assert "OPERON_REMOTE" in capsys.readouterr().err
    assert not pairing.state_file().exists()


def test_a_bad_name_is_refused(capsys) -> None:
    assert cli.main(["remote", "pair", "--name", "x\n\x1b[2J"]) == 1
