"""KAN-376: one masker for every place that hides secrets; the run log masks with it too."""

from __future__ import annotations

import json
import logging
import urllib.parse
from pathlib import Path

import pytest

from operon.core import run_logging, secret_text, vault


@pytest.fixture
def vault_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.delenv("OPERON_SECRETS", raising=False)  # the flag is off
    return tmp_path


def _value() -> str:
    return "pa" + "ss&w0" + 'rd"x'  # built from pieces so no scan reads it as a key


def test_the_run_log_masks_url_and_json_forms_with_the_flag_off(vault_dir: Path) -> None:
    value = _value()
    vault.set_secret("pw", value)
    assert not vault.secrets_enabled()
    url_form = urllib.parse.quote(value, safe="")
    json_form = json.dumps({"p": value})
    for line in (f"GET /?q={url_form}", f"body {json_form}", f"raw {value}", f"repr {value!r}"):
        out = run_logging._redact_secrets(line)
        assert "w0rd" not in out and "w0%72d" not in out and "[secret]" in out, line


def test_the_masker_cache_follows_vault_writes(vault_dir: Path) -> None:
    masker = secret_text.Masker()
    assert masker.mask("hello zq7Xk9pw") == "hello zq7Xk9pw"
    vault.set_secret("a", "zq7Xk9pw")
    assert masker.mask("hello zq7Xk9pw") == "hello [secret]"
    vault.set_secret("a", "mm4Tr8vb")  # replaced: same name, new value
    assert masker.mask("zq7Xk9pw mm4Tr8vb") == "zq7Xk9pw [secret]"
    vault.delete_secret("a")
    assert masker.mask("mm4Tr8vb") == "mm4Tr8vb"


def test_mask_json_masks_values_and_keys_walked(vault_dir: Path) -> None:
    vault.set_secret("a", "zq7Xk9pw")
    out = secret_text.Masker().mask_json({"k": ["zq7Xk9pw", 1], "zq7Xk9pw": "x"})
    assert out == {"k": ["[secret]", 1], "[secret]": "x"}


def test_a_thousand_log_lines_read_the_vault_once(vault_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    vault.set_secret("a", "zq7Xk9pw")
    reads: list[str] = []
    real = vault.get_secret
    monkeypatch.setattr(vault, "get_secret", lambda name: (reads.append(name), real(name))[1])
    masker = secret_text.Masker()
    for i in range(1000):
        assert masker.mask(f"line {i} zq7Xk9pw") == f"line {i} [secret]"
    assert len(reads) == 1


def test_redact_covers_the_same_forms_as_the_masker() -> None:
    value = _value()
    forms = [value, json.dumps(value)[1:-1], urllib.parse.quote(value, safe=""), repr(value), repr(value)[1:-1]]
    out = vault.redact({"a": " | ".join(forms), "b": [value]}, [value])
    assert "w0rd" not in json.dumps(out) and "w0%72d" not in json.dumps(out)
    assert vault.redact("plain", []) == "plain"


@pytest.mark.parametrize("value", ['zq"X9\\kv7w', "zqX'9kv7w", "zq\tX9kv7w", 'a"b\'c\\d'])
def test_both_python_repr_quote_styles_are_masked(value: str) -> None:
    double = "".join("\\" + c if c == '"' else repr(c)[1:-1] for c in value)
    single = "".join("\\" + c if c == "'" else repr(c)[1:-1] for c in value)
    for form in (double, single, repr(value)[1:-1]):
        assert secret_text.mask_values(f"x {form} y", [value]) == "x [secret] y"


def test_the_log_handler_masks_a_stored_secret(vault_dir: Path) -> None:
    vault.set_secret("a", "zq7Xk9pw")
    run_dir = vault_dir / "run1"
    run_dir.mkdir()
    handler = run_logging.RunLogFileHandler()
    record = logging.LogRecord("operon.t", logging.INFO, __file__, 1, "typed zq7Xk9pw", None, None)
    record.run_log_dir = str(run_dir)
    record.run_tag = ""
    record.run_id = "r"
    record.step = 1
    handler.emit(record)
    text = (run_dir / run_logging.LOG_FILE_NAME).read_text(encoding="utf-8")
    assert "zq7Xk9pw" not in text and "[secret]" in text
