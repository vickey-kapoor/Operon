"""KAN-103: redaction knows the JSON serialization, so a masked document stays valid JSON."""

from __future__ import annotations

import json

from operon.core.secret_text import clean_json_text, clean_jsonl_text

PIN = "1234"
QUOTED = 'pa"ss\\word'
UNICODE = "pässwörd☃"


def _needles(*values: str) -> list[str]:
    out: set[str] = set()
    for value in values:
        out.add(value)
        out.add(json.dumps(value)[1:-1])
    return sorted(out, key=len, reverse=True)


def test_a_numeric_pin_keeps_json_valid_and_the_number_masked() -> None:
    text = json.dumps({"x": 1234, "list": [1234, 51234], "note": "pin 1234", "n": 1234.5}, indent=2)
    out = json.loads(clean_json_text(text, _needles(PIN)))
    assert out["x"] == "[secret]"
    assert out["list"] == ["[secret]", 51234]
    assert out["note"] == "pin [secret]"
    assert out["n"] == 1234.5


def test_a_numeric_pin_keeps_every_jsonl_line_valid() -> None:
    text = "\n".join(json.dumps(row) for row in ({"step_index": 1, "v": 1234}, {"step_index": 2, "t": "a1234b"})) + "\n"
    cleaned = clean_jsonl_text(text, _needles(PIN))
    rows = [json.loads(line) for line in cleaned.splitlines()]
    assert rows == [{"step_index": 1, "v": "[secret]"}, {"step_index": 2, "t": "a[secret]b"}]
    assert cleaned.endswith("\n")


def test_a_secret_inside_a_longer_string_and_a_key_is_masked() -> None:
    text = json.dumps({"url": "https://x/?p=hunter2-long&q=1", "hunter2-long": 1})
    cleaned = clean_json_text(text, _needles("hunter2-long"))
    assert "hunter2-long" not in cleaned
    assert json.loads(cleaned) == {"url": "https://x/?p=[secret]&q=1", "[secret]": 1}


def test_quotes_backslashes_and_non_ascii_are_masked() -> None:
    for secret in (QUOTED, UNICODE):
        for ensure_ascii in (True, False):
            text = json.dumps({"a": f"typed {secret} here", "b": [secret]}, ensure_ascii=ensure_ascii)
            cleaned = clean_json_text(text, [secret])  # only the raw value: parsing finds it
            assert secret not in cleaned
            assert json.dumps(secret)[1:-1] not in cleaned
            assert json.loads(cleaned) == {"a": "typed [secret] here", "b": ["[secret]"]}


def test_unparseable_json_is_still_masked() -> None:
    cleaned = clean_json_text('{"a": "hunter2-long", broken', _needles("hunter2-long"))
    assert "hunter2-long" not in cleaned
    lines = clean_jsonl_text('{"a": "hunter2-long"}\n{"a": hunter2-long, nope\n', _needles("hunter2-long"))
    assert "hunter2-long" not in lines
    assert json.loads(lines.splitlines()[0]) == {"a": "[secret]"}


def test_an_authorization_value_is_masked_whatever_its_type() -> None:
    cleaned = clean_json_text(json.dumps({"headers": {"Authorization": "Bearer abcdefgh12345678", "n": 5}}), [])
    assert json.loads(cleaned) == {"headers": {"Authorization": "[secret]", "n": 5}}


def test_needles_cover_url_and_html_forms(tmp_path, monkeypatch) -> None:
    import urllib.parse

    from operon.core import vault
    from operon.core.secret_text import clean_text, secret_needles

    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    value = 'p@ss w0rd!é"x'
    vault.set_secret("odd", value)
    needles = secret_needles()
    assert len(needles) == len(set(needles)) and "" not in needles
    for form in (value, json.dumps(value)[1:-1], urllib.parse.quote(value, safe=""), urllib.parse.quote_plus(value)):
        assert form in needles
    url = f"https://example.com/login?pw={urllib.parse.quote(value, safe='')}&alt={urllib.parse.quote_plus(value)}"
    assert "w0rd" not in clean_text(url, needles) and "%C3%A9" not in clean_text(url, needles)
    body = json.dumps({"q": value})
    assert "w0rd" not in clean_text(body, needles)
    assert "w0rd" not in clean_text(f"<p>{__import__('html').escape(value)}</p>", needles)


def test_key_shapes_match_only_at_a_token_start() -> None:
    from operon.core.secret_text import clean_text

    tail = "3f2a9c8b7d6e5f4a3b2c1d0e9f8a7b6c"
    key = "sk-" + tail
    assert clean_text(f"key {key} end", []) == "key [secret] end"
    assert clean_text(f"key={key}", []) == "key=[secret]"
    for text in (f"task-{tail}", f"/runs/ask-{tail}/step_1", f"mask-{tail}"):
        assert clean_text(text, []) == text


def test_needles_cover_repr_and_numeric_html_apostrophe(tmp_path, monkeypatch) -> None:
    import html

    from operon.core import vault
    from operon.core.secret_text import clean_text, secret_needles

    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    value = "it's a \"mix\" w0rd"
    vault.set_secret("odd", value)
    needles = secret_needles()
    assert repr(value)[1:-1] in needles
    assert html.escape(value).replace("&#x27;", "&#39;") in needles
    for form in (repr(value), html.escape(value).replace("&#x27;", "&#39;")):
        assert "w0rd" not in clean_text(form, needles)


def test_a_float_form_of_a_numeric_secret_is_masked_in_json() -> None:
    text = json.dumps({"a": 4821.0, "b": 4821, "c": 4821.5, "d": [4821.0]})
    out = json.loads(clean_json_text(text, _needles("4821")))
    assert out == {"a": "[secret]", "b": "[secret]", "c": 4821.5, "d": ["[secret]"]}
