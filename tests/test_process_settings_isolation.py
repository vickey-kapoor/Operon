"""KAN-495: what a test does to the process's settings is gone before the next test."""

from __future__ import annotations

import logging
import os

import pytest

from operon.core import secret_text, vault

_WORD = "hunter2-Zebra-Quartz-78"
_LOGGERS = ("operon", "uvicorn.error", None)


@pytest.mark.parametrize("round_number", [1, 2])
def test_no_test_starts_with_the_settings_another_left(round_number: int, monkeypatch) -> None:
    """The first round leaves them all behind; the second must not see them."""
    assert "OPERON_LEFT_BEHIND" not in os.environ and "OPERON_SET_BY_CODE" not in os.environ
    assert os.environ.get("OPERON_DONE_CHECK") == "off"
    assert [logging.getLogger(name).level for name in _LOGGERS] == [logging.NOTSET, logging.NOTSET, logging.WARNING]
    assert logging.root.manager.disable == logging.NOTSET
    server = logging.getLogger("uvicorn.access")
    assert (server.handlers, server.propagate) == ([], True)
    # The two caches: what records mask, and what the model reads.
    masker = secret_text.default_masker()
    assert masker.mask(_WORD) == masker.model.mask(_WORD) == _WORD

    os.environ["OPERON_LEFT_BEHIND"] = "yes"
    del os.environ["OPERON_DONE_CHECK"]
    os.environ["OPERON_SET_BY_CODE"] = "yes"  # as operon's key loading does
    monkeypatch.delenv("OPERON_SET_BY_CODE")  # its undo sets the variable again
    for name in _LOGGERS:
        logging.getLogger(name).setLevel(logging.ERROR)
    logging.disable(logging.WARNING)
    server.addHandler(logging.NullHandler())
    server.propagate = False
    secret_text._MASKER = secret_text.Masker()
    monkeypatch.setattr(vault, "stored_secret_values", lambda strict=False: [_WORD])
    assert _WORD not in secret_text.default_masker().mask(_WORD)
    assert _WORD not in secret_text.default_masker().model.mask(_WORD)
