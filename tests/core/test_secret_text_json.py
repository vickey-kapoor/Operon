"""KAN-103: redaction knows the JSON serialization, so a masked document stays valid JSON."""

from __future__ import annotations

import json
import time

import pytest

from operon.core import secret_text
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


def _vault_needles(tmp_path, monkeypatch, value: str):
    from operon.core import vault
    from operon.core.secret_text import secret_needles

    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    vault.set_secret("pw", value)
    return secret_needles()


def test_a_browser_encoded_value_is_masked(tmp_path, monkeypatch) -> None:
    from operon.core.secret_text import clean_text

    needles = _vault_needles(tmp_path, monkeypatch, "p@ss!word")
    for text in (
        "https://x.example/login?password=p%40ss!word",  # a browser leaves ! unescaped
        "https://x.example/login?password=p%40ss%21word",  # mixed form
        "https://x.example/login?password=p%40ss%21word".replace("%40", "%40").lower(),
        "q=P%40SS!WORD".replace("P%40SS!WORD", "p%40ss!word"),
    ):
        out = clean_text(text, needles)
        assert "word" not in out.split("=")[-1], out
    assert "ss!word" not in clean_text("x=p%40ss!word", needles)
    assert "%40" not in clean_text("x=p%40ss!word&y=1", needles)


def test_lowercase_hex_default_safe_and_plus_forms_are_masked(tmp_path, monkeypatch) -> None:
    import urllib.parse

    from operon.core.secret_text import clean_text

    needles = _vault_needles(tmp_path, monkeypatch, "a/b c*d")
    forms = ("a%2fb%20c*d", "a%2Fb+c*d", urllib.parse.quote("a/b c*d"), "a/b+c%2ad")
    for form in forms:
        out = clean_text(f"u?v={form}&z=1", needles)
        assert "c*d" not in out and "%20c" not in out and "+c" not in out, out
    plus = _vault_needles(tmp_path, monkeypatch, "a b*c")
    assert "b*c" not in clean_text("t=a+b*c", plus)


def test_non_ascii_percent_forms_are_masked(tmp_path, monkeypatch) -> None:
    from operon.core.secret_text import clean_text

    needles = _vault_needles(tmp_path, monkeypatch, "pässw0rd")
    assert "w0rd" not in clean_text("x=p%C3%A4ssw0rd", needles)
    assert "w0rd" not in clean_text("x=p%c3%a4ssw0rd", needles)


def test_unrelated_text_is_untouched_and_a_big_text_is_fast(tmp_path, monkeypatch) -> None:
    import time

    from operon.core.secret_text import clean_text

    needles = _vault_needles(tmp_path, monkeypatch, "p@ss!word")
    assert clean_text("https://x.example/a?b=c%40d&run=abc123", needles) == "https://x.example/a?b=c%40d&run=abc123"
    big = ("p%40ss%21wor " * 600) + "tail p%40ss!word " + ("%40%40 ss! " * 600)
    start = time.process_time()
    out = clean_text(big, needles)
    assert time.process_time() - start < 2.0
    assert "p%40ss!word" not in out and len(big) > 10_000


def test_escaped_json_authorization_basic_and_bearer_are_masked() -> None:
    from operon.core.secret_text import clean_text

    basic = "dXNl" + "cjpwYXNzd29yZA"
    text = '{\\"Authorization\\": \\"Basic ' + basic + '\\"}'
    assert basic not in clean_text(text, [])
    plain = 'Authorization: Basic ' + basic
    assert basic not in clean_text(plain, [])
    bearer = "abcd" + "efgh12345678"
    assert bearer not in clean_text('{\\"authorization\\": \\"Bearer ' + bearer + '\\"}', [])


def test_more_secret_shapes_are_masked_and_ordinary_text_is_not() -> None:
    from operon.core.secret_text import clean_text

    jwt = "eyJhbGciOi" + "." + "eyJzdWIiOiIxIn0" + "." + "c2lnbmF0dXJl"
    aws = "AKIA" + "ABCDEFGHIJKLMNOP"
    cases = {
        "Cookie: sessionid=abc123; theme=dark": "abc123",
        "Set-Cookie: sid=zzz999; Path=/": "zzz999",
        "X-Api-Key: k3y" + "value99": "value99",
        '{"x-api-key": "k3y' + 'value99"}': "value99",
        "https://a.example/p?api_key=q1w2e3r4&z=1": "q1w2e3r4",
        "https://a.example/p?z=1&access_token=tok" + "en123": "token123",
        "https://a.example/p?password=hunt" + "er2&z=1": "hunter2",
        "https://a.example/p?pwd=s3" + "cr3t": "s3cr3t",
        "id " + aws + " end": aws,
        "jwt " + jwt: jwt,
    }
    for text, secret in cases.items():
        assert secret not in clean_text(text, []), text
    assert clean_text("https://a.example/p?z=1&page=2", []) == "https://a.example/p?z=1&page=2"
    for plain in ("run-2026-12-01-abc123 step_4 AKIAXX", "key press keyboard monkey", "see eyJ only"):
        assert clean_text(plain, []) == plain


def test_base64_of_a_stored_value_is_masked(tmp_path, monkeypatch) -> None:
    import base64

    from operon.core.secret_text import clean_text

    needles = _vault_needles(tmp_path, monkeypatch, "hunter2-vault")
    encoded = base64.b64encode(b"hunter2-vault").decode()
    assert encoded not in clean_text(f"Authorization-ish {encoded}", needles)


def test_sensitive_header_values_are_masked_inside_parsed_json() -> None:
    from operon.core.secret_text import SENSITIVE_HEADERS

    secret = "custom-key-" + "value-77"
    for name in ("x-api-key", "X-Api-Key", "Cookie", "Set-Cookie", "api-key", "Proxy-Authorization", "x-auth-token", "Authorization"):
        assert name.lower() in SENSITIVE_HEADERS
        doc = {name: secret, "headers": {name: [secret], "other": "fine"}, "cookie_count": 3, "keyboard": "us"}
        out = json.loads(clean_json_text(json.dumps(doc, indent=2), []))
        assert secret not in json.dumps(out), name
        assert out["cookie_count"] == 3 and out["keyboard"] == "us" and out["headers"]["other"] == "fine"
        line_out = clean_jsonl_text(json.dumps(doc) + "\n" + json.dumps({"headers": {name: secret}}), [])
        assert secret not in line_out
        for line in line_out.splitlines():
            json.loads(line)


def test_the_text_rules_use_the_same_header_set() -> None:
    from operon.core.secret_text import SENSITIVE_HEADERS, clean_text

    for name in SENSITIVE_HEADERS:
        value = "sid=v4lue99" if "cookie" in name else "v4lue99"  # a cookie is name=value pairs
        assert "v4lue99" not in clean_text(f"{name.title()}: {value}", []), name
    assert clean_text("cookie_count: 3 keyboard: us", []) == "cookie_count: 3 keyboard: us"


# Measured on a 200 KB text. Before the first fix: "a." 68 s, "a-" 69 s, "eyJ-" 52 s, "eyJ." 35 s, "a1+.-" 27 s; before the
# second: "eyJé" 13 s, "eyJ٣" 21 s, "cookie:" 11 s, "set-cookie:" 13 s. After: about 0.02 s each. A crafted text must not
# make the test hang, so each runs in a child process with a hard timeout (a regex holds the GIL, a thread cannot time out).
_SHAPE_UNITS = [
    "a.", "a-", "eyJ-", "eyJ.", "a1+.-", "ab://", "cookie: a=b; ", "cookie: a=b=c=", "?key=?", "AKIA", "sk-",
    "Authorization: ", "cookie:", "set-cookie:", "eyJé", "eyJ٣", "Basic ", "Bearer ", "x-api-key:", "Cookie: ",
    "Authorization: Negotiate ", '"Authorization": "x ', "aws_secret_access_key=", "-u a:", "-----BEGIN PRIVATE KEY-----", "ya29.",
    "-u=", "--user=", "--user=a-u=", "?code=?", "Authorization: \"", "-u a:b ",
    "Authorization:\xa0", "x-api-key:\u2003", "Cookie:\xa0a=b; ", "\xa0\xa0", "Basic aaaaaaaaaaaa",
]
_SHAPE_UNITS += ["é" + unit for unit in list(_SHAPE_UNITS)]  # a non-ASCII prefix of every unit


@pytest.mark.parametrize("unit", _SHAPE_UNITS)
def test_secret_shapes_run_in_linear_time(unit: str) -> None:
    import os
    import subprocess
    import sys
    import time

    code = (
        "import sys, time\n"
        "from operon.core.secret_text import clean_text\n"
        "unit = sys.argv[1]\n"
        "text = unit * (200_000 // len(unit))\n"
        "start = time.process_time()\n"
        "clean_text(text, [])\n"
        "print(time.process_time() - start)\n"
    )
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    started = time.monotonic()
    try:
        done = subprocess.run([sys.executable, "-c", code, unit], capture_output=True, text=True, timeout=30, env=env, encoding="utf-8")
    except subprocess.TimeoutExpired:
        pytest.fail(f"cleaning 200 KB of {unit!r} took over 30 s")
    assert done.returncode == 0, done.stderr
    assert float(done.stdout.strip()) < 1.0, f"{unit!r}: {done.stdout.strip()} s (started {started})"


def test_cookie_rule_masks_pairs_not_prose() -> None:
    from operon.core.secret_text import clean_text

    prose = "The cookie: banner covers the page, click Accept"
    assert clean_text(prose, []) == prose
    out = clean_text("Cookie: sessionid=abc123; theme=dark\nnext line", [])
    assert "abc123" not in out and "dark" not in out and "next line" in out


def test_query_rule_does_not_eat_a_following_question_mark_or_semicolon() -> None:
    from operon.core.secret_text import clean_text

    out = clean_text("https://a.example/p?token=abc123?next=1;x=2", [])
    assert "abc123" not in out and "?next=1;x=2" in out


def test_base64_is_skipped_for_a_short_value_and_html_entities_are_masked(tmp_path, monkeypatch) -> None:
    import base64

    from operon.core.secret_text import clean_text

    short = _vault_needles(tmp_path, monkeypatch, "ab12")
    assert base64.b64encode(b"ab12").decode() not in short
    long = _vault_needles(tmp_path, monkeypatch, "p@ss!word")
    assert "word" not in clean_text("p&#x40;ss!word and p&#64;ss&#33;word and p&#X40;ss!word", long)


def test_a_bare_cookie_line_is_masked_but_prose_is_not() -> None:
    from operon.core.secret_text import clean_text

    assert "abc123token" not in clean_text("GET /\nCookie: abc123token\nHost: x", [])
    assert "abc123token" not in clean_text("Set-Cookie: abc123token", [])
    prose = "The cookie: banner covers the page"
    assert clean_text(prose, []) == prose


def test_header_pairs_stored_as_data_are_masked() -> None:
    har = {"headers": [{"name": "Authorization", "value": "Basic xyz-secret"}, {"name": "Accept", "value": "text/html"}]}
    out = json.loads(clean_json_text(json.dumps(har), []))
    assert out["headers"][0]["value"] == "[secret]" and out["headers"][0]["name"] == "Authorization"
    assert out["headers"][1] == {"name": "Accept", "value": "text/html"}
    pairs = json.loads(clean_json_text(json.dumps({"h": [["cookie", "sid=zzz"], ["Accept", "x"]]}), []))
    assert pairs["h"] == [["cookie", "[secret]"], ["Accept", "x"]]


def test_basic_credentials_are_masked_but_the_word_basic_is_not() -> None:
    from operon.core.secret_text import clean_text

    token = "dXNlcjpwYXNz" + "d29yZA=="
    assert token not in clean_text(f"sent Basic {token} to the server", [])
    for prose in ("a basic settings page", "Basic Settings are shown", "basic overview of everything"):
        assert clean_text(prose, []) == prose


def test_unicode_spaces_after_a_header_name_do_not_leak_the_value() -> None:
    from operon.core.secret_text import clean_text

    token = "abcdefghij" + "k99"
    for space in ("\xa0", "\u2003", "\u202f", "\u3000"):
        for text in (
            f"Authorization:{space}Bearer {token}",
            f"Authorization:{space}Basic {token}",
            f"X-Api-Key:{space}{token}",
            f"Cookie:{space}sid={token}; t=1",
            f"Authorization: Bearer{space}{token}",
        ):
            assert token not in clean_text(text, []), repr(text)
    assert "next" in clean_text("X-Api-Key:\u2003abcdefgh\u2003next", [])  # a Unicode space still ends the value


def test_basic_prose_is_not_masked() -> None:
    from operon.core.secret_text import clean_text

    for prose in ("the basic toString method", "Use basic iPhone12 mode", "a basic configuration page", "basic shortTok1"):
        assert clean_text(prose, []) == prose
    assert "dXNlcjpwYXNzd29yZA" not in clean_text("sent Basic dXNlcjpwYXNzd29yZA== now", [])


def test_a_multi_word_cookie_line_is_prose_and_a_single_token_is_masked() -> None:
    from operon.core.secret_text import clean_text

    prose = "cookie: consent banner dismissed"
    assert clean_text(prose, []) == prose
    assert clean_text("Set-Cookie: abc123token", []) == "Set-Cookie: [secret]"
    assert clean_text("a\nCookie: abc123token  \nb", []) == "a\nCookie: [secret]\nb"


def test_har_pairs_are_matched_in_any_key_case() -> None:
    out = json.loads(clean_json_text(json.dumps([{"Name": "Authorization", "Value": "tok-value"}, {"NAME": "cookie", "value": "sid=1"}]), []))
    assert out[0]["Value"] == "[secret]" and out[0]["Name"] == "Authorization"
    assert out[1]["value"] == "[secret]"


def test_a_very_long_stored_value_skips_the_per_value_pattern(tmp_path, monkeypatch) -> None:
    import time

    from operon.core.secret_text import clean_text, encoded_pattern

    value = "q7" * 10_000
    needles = _vault_needles(tmp_path, monkeypatch, value)
    # none for the whole 20 KB value, only for pieces of at most 1,024 characters of it (KAN-464)
    assert all(len(p.pattern) <= len(encoded_pattern(value[:1024]).pattern) for p in needles.patterns)
    start = time.process_time()
    out = clean_text(("zz" + value[:1500]) * 100 + value, needles)
    assert time.process_time() - start < 1.0 and value not in out


_SCHEME_HEADERS = {
    "Negotiate": "Authorization: Negotiate YIIabcdef12345",
    "Digest": 'Authorization: Digest username="bob", realm="x", response="d41d8cd98f00b204e9800998ecf8427e"',
    "AWS4": "Authorization: AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20261217/us/s3/aws4_request, Signature=5d672d79c15b13162d9279b0855cfba6",
    "NTLM": "Authorization: NTLM TlRMTVNTUAABAAAAB4IIAAAAAAAAAAAA",
    "ApiKey": "Authorization: ApiKey k3yv4lue99887766",
    "Key": "Proxy-Authorization: Key k3yv4lue99887766",
    "SSWS": "Authorization: SSWS 00abcdefSECRETtoken123",
}


@pytest.mark.parametrize("name", list(_SCHEME_HEADERS))
def test_any_authorization_scheme_is_masked_whole(name: str) -> None:
    from operon.core.secret_text import clean_text

    header = _SCHEME_HEADERS[name]
    secret = header.split(" ", 2)[2] if header.startswith("Authorization") else header.split(" ", 2)[2]
    assert clean_text(header, []) in ("Authorization: [secret]", "Proxy-Authorization: [secret]")
    inside = json.dumps({"cmd": f"curl -v https://x.example/a {header}"})
    cleaned = json.loads(clean_json_text(inside, []))["cmd"]
    assert secret.split(",")[-1].strip() not in cleaned and "[secret]" in cleaned
    quoted = json.loads(clean_json_text(json.dumps({"h": json.dumps({"Authorization": secret})}), []))["h"]
    assert secret not in quoted


def test_a_bare_cookie_line_with_crlf_is_masked() -> None:
    from operon.core.secret_text import clean_text

    assert clean_text("a\r\nCookie: abc123token\r\nb", []) == "a\r\nCookie: [secret]\r\nb"


def test_a_huge_integer_and_deep_json_fall_back_to_plain_text(tmp_path, monkeypatch) -> None:
    needles = _vault_needles(tmp_path, monkeypatch, "hunter2-deep")
    huge = '{"n": ' + "9" * 400 + ', "t": "hunter2-deep"}'
    out = clean_json_text(huge, needles)
    assert "hunter2-deep" not in out
    jsonl = clean_jsonl_text(huge + "\n" + '{"a": 1}', needles)
    assert "hunter2-deep" not in jsonl and jsonl.endswith('{"a": 1}')
    deep = "[" * 3000 + '"hunter2-deep"' + "]" * 3000
    assert "hunter2-deep" not in clean_json_text(deep, needles)


def test_long_stored_values_still_get_the_cheap_encoded_forms(tmp_path, monkeypatch) -> None:
    import urllib.parse

    from operon.core.secret_text import clean_text

    value = "p@ss word!" * 150  # over 1 KB: no per-value pattern
    needles = _vault_needles(tmp_path, monkeypatch, value)
    for form in (
        urllib.parse.quote(value, safe=""),
        urllib.parse.quote_plus(value),
        __import__("re").sub(r"%[0-9A-F]{2}", lambda m: m.group().lower(), urllib.parse.quote(value, safe="")),
        json.dumps(value)[1:-1],
    ):
        out = clean_text("x=" + form + "&y=1", needles)
        assert "p%40ss" not in out and "p@ss" not in out, form[:30]


def test_more_unknown_secret_shapes_are_masked_and_prose_is_not() -> None:
    from operon.core.secret_text import clean_text

    # Test values are built from pieces so the repo secret scan does not read them as real keys.
    dashes = "-" * 5
    begin, end = dashes + "BEGIN RSA " + "PRIVATE KEY" + dashes, dashes + "END RSA " + "PRIVATE KEY" + dashes
    pem = begin + "\nMIIEowIBAAKCAQEA1234abcd\n+/xyz==\n" + end
    out = clean_text(f"key:\n{pem}\nafter", [])
    assert "MIIEow" not in out and out.endswith("after")
    assert "MIIEow" not in clean_text(dashes + "BEGIN " + "PRIVATE KEY" + dashes + "\nMIIEowIBAAKCAQEA1234abcd", [])  # no END line
    assert "a0AfH6SMB" not in clean_text("tok ya29.a0AfH6SMBabcdefghijklmnopqr end", [])
    aws_name = "aws_secret_" + "access_key"
    assert "wJalr" not in clean_text(aws_name + " = " + "wJalrXUtn" + "FEMI/K7MDENG", [])
    user_pass = "bob" + ":" + "pw123"
    for flag in ("-u", "--user"):
        assert "pw123" not in clean_text("curl " + flag + " " + user_pass + " https://x", [])
    for name in ("client_secret", "id_token", "refresh_token", "access_token", "password", "sig"):
        assert "abc999" not in clean_text(f"https://x/?z=1&{name}=abc999&q=2", [])
    for prose in (
        "use the -u flag for user mode", "the ya29 build number", "begin private key rotation", "aws secret access policy",
        "https://x/?signature=1&token_count=3",
    ):
        assert clean_text(prose, []) == prose


def test_exact_secret_json_keys_are_masked_and_look_alikes_are_not() -> None:
    doc = {"Password": "p1", "passwd": "p2", "API_KEY": "k", "apikey": "k2", "access_token": "t", "refresh_token": "t",
           "id_token": "t", "client_secret": "c", "secret": "s", "token": "tt", "nested": {"token": {"a": 1}},
           "token_count": 5, "tokens": 6, "secrets_found": 0, "password_hint": "blue"}
    out = json.loads(clean_json_text(json.dumps(doc), []))
    for key in ("Password", "passwd", "API_KEY", "apikey", "access_token", "refresh_token", "id_token", "client_secret", "secret", "token"):
        assert out[key] == "[secret]", key
    assert out["nested"] == {"token": "[secret]"}
    assert (out["token_count"], out["tokens"], out["secrets_found"], out["password_hint"]) == (5, 6, 0, "blue")


def test_escaped_quotes_inside_a_quoted_authorization_value_do_not_end_it() -> None:
    from operon.core.secret_text import clean_text

    bs, q = chr(92), chr(34)
    credential = "cred" + "ential"
    plain = '{"Authorization": "Digest username=\\"bob\\", response=\\"' + credential + '\\""}'
    assert credential not in clean_text(plain, [])
    assert json.loads(clean_text(plain, []))["Authorization"] == "[secret]"  # still valid JSON
    nested = json.dumps({"x": plain})  # a header inside a JSON string: one more level of escapes
    assert credential not in clean_text(nested, [])
    assert credential not in clean_text(json.dumps({"x": nested}), [])  # two levels
    assert credential not in clean_json_text(plain, [])
    assert credential not in clean_json_text(nested, [])
    sq = "Authorization: 'Digest u=" + bs + "'b" + bs + "', r=" + bs + "'" + credential + bs + "''"
    assert credential not in clean_text(sq, [])
    single = '{"X-Api-Key": "abc' + bs + q + credential + '", "Cookie": "a=b' + bs + q + credential + '; t=1"}'
    assert credential not in clean_text(single, [])


@pytest.mark.parametrize("unit", ["BQ", "BB", "BBQ", "BBBQ", "aBQbBB"])
def test_long_escape_runs_after_a_quoted_header_run_in_linear_time(unit: str) -> None:
    import os
    import subprocess
    import sys

    code = (
        "import sys, time\n"
        "from operon.core.secret_text import clean_text\n"
        "bs, q = chr(92), chr(34)\n"
        "unit = sys.argv[1].replace('B', bs).replace('Q', q)\n"
        "text = 'Authorization: ' + q + unit * (200_000 // len(unit))\n"
        "text += chr(10) + (q + 'Authorization' + bs + q + ': ' + bs + q + unit) * 3000\n"
        "start = time.process_time()\n"
        "clean_text(text, [])\n"
        "print(time.process_time() - start)\n"
    )
    try:
        done = subprocess.run([sys.executable, "-c", code, unit], capture_output=True, text=True, timeout=30, env=dict(os.environ), encoding="utf-8")
    except subprocess.TimeoutExpired:
        pytest.fail(f"cleaning a long run of {unit!r} took over 30 s")
    assert done.returncode == 0, done.stderr
    assert float(done.stdout.strip()) < 1.0, (unit, done.stdout)


def test_the_standalone_redaction_marker_matches_the_vaults() -> None:
    from operon.core import secret_text, vault

    assert secret_text.REDACTED == vault.REDACTED


def test_curl_user_masks_and_a_lone_flag_or_code_prose_stays() -> None:
    from operon.core.secret_text import clean_text

    user = "bob:pw" + "9988"
    assert "9988" not in clean_text(f"curl -u {user} https://x", [])
    assert "9988" not in clean_text(f"curl --user={user} https://x", [])
    assert "9988" not in clean_text("https://x/cb?code=ab" + "9988&state=1", [])
    for prose in ("run with -u for unbuffered output", "the error code= missing"):
        assert clean_text(prose, []) == prose


def _two_values(tmp_path, monkeypatch, first: str, second: str):
    from operon.core import vault
    from operon.core.secret_text import secret_needles

    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    vault.set_secret("a", first)
    vault.set_secret("b", second)
    return secret_needles()


@pytest.mark.parametrize("order", [("1234", "PIN1234!?"), ("PIN1234!?", "1234")])
def test_a_short_value_inside_a_longer_one_cannot_break_its_encoded_match(tmp_path, monkeypatch, order) -> None:
    from operon.core.secret_text import clean_text

    needles = _two_values(tmp_path, monkeypatch, *order)
    out = clean_text("https://example.test/?q=PIN1234!%3F&n=1234", needles)
    assert out == "https://example.test/?q=[secret]&n=[secret]"
    assert "PIN" not in clean_text("x PIN1234!? y", needles) and "%3F" not in out


def test_a_short_value_inside_the_base64_and_html_forms_of_a_longer_one(tmp_path, monkeypatch) -> None:
    import base64

    from operon.core.secret_text import clean_text

    long_value = "longer-sec" + "ret-value!"
    encoded = base64.b64encode(long_value.encode()).decode()
    short = encoded[4:8]
    needles = _two_values(tmp_path, monkeypatch, short, long_value)
    assert clean_text(f"v={encoded}", needles) == "v=[secret]"  # not "bG9u[secret]..." with the rest of the base64 left
    html_long = "p@ss1234" + "word"
    needles = _two_values(tmp_path, monkeypatch, "1234", html_long)
    out = clean_text("a p&#x40;ss1234word b", needles)
    assert out == "a [secret] b"


def test_padded_entity_zeros_are_shortened_in_linear_time() -> None:
    assert secret_text.collapse_padded_entities("&#000000000065; &#X000000000041; &#00000000") == (
        "&#000000065; &#X000000041; &#0000000"
    )
    assert secret_text.collapse_padded_entities("0000000000 &#065;") == "0000000000 &#065;"
    for unit in ("&#0000000", "&#x", "&#" + "0" * 1_000):
        text = unit * (200_000 // len(unit))
        started = time.process_time()
        secret_text.collapse_padded_entities(text)
        assert time.process_time() - started < 1


@pytest.mark.parametrize("ensure_ascii", [True, False])
@pytest.mark.parametrize("levels", [1, 2, 3])
@pytest.mark.parametrize("value", [QUOTED, UNICODE, "first-line\nsecond-line"], ids=["quoted", "unicode", "newline"])
def test_json_inside_json_is_masked(value: str, levels: int, ensure_ascii: bool) -> None:
    def nested(inner: str) -> str:
        for _ in range(levels):
            inner = json.dumps({"p": inner}, ensure_ascii=ensure_ascii)
        return inner

    out = secret_text.build_needles([value]).mask(nested(value))

    assert out == nested("[secret]")


def test_json_levels_with_different_ensure_ascii_are_masked() -> None:
    needles = secret_text.build_needles([UNICODE + QUOTED])
    for inner, outer in ((False, True), (True, False)):
        def nested(value: str, inner: bool = inner, outer: bool = outer) -> str:
            return json.dumps({"o": json.dumps({"i": value}, ensure_ascii=inner)}, ensure_ascii=outer)

        assert needles.mask(nested(UNICODE + QUOTED)) == nested("[secret]")


@pytest.mark.parametrize("value", ['a"b', "a\\7"], ids=["quote", "backslash"])
def test_a_short_typed_value_in_json_inside_json_is_masked(value: str) -> None:
    needles = secret_text.Needles()
    needles.set_short([value])
    for levels in (1, 2, 3):
        def nested(inner: str, levels: int = levels) -> str:
            for _ in range(levels):
                inner = json.dumps({"p": inner})
            return inner

        assert needles.mask_short(nested(value)) == nested("[secret]"), levels


# KAN-689: a traceback or a log shows a JSON text as a Python string literal. Made-up values, built from pieces.
_REPR_VALUES = {
    "quote": 'pa"ss-' + "word1",
    "backslash": "pa\\ss-" + "word1",
    "both quotes": "p'a\"s-" + "word1",
    "non-ascii": "pässword-" + "one",
    "newline": "pass\nword-" + "one",
}


def _json_levels(data: object, levels: int, ensure_ascii: bool) -> str:
    for _ in range(levels):
        data = json.dumps(data, ensure_ascii=ensure_ascii)
    return str(data)


@pytest.mark.parametrize("ensure_ascii", [True, False])
@pytest.mark.parametrize("levels", [1, 2, 3])
@pytest.mark.parametrize("value", list(_REPR_VALUES.values()), ids=list(_REPR_VALUES))
def test_the_repr_of_json_is_masked(value: str, levels: int, ensure_ascii: bool) -> None:
    needles = secret_text.build_needles([value])
    # The same text around another value is what the masked text must be, character for character.
    shown = repr(_json_levels("[secret]", levels, ensure_ascii))
    assert needles.mask(repr(_json_levels(value, levels, ensure_ascii))) == shown


def test_the_repr_of_json_beside_a_quote_is_masked() -> None:
    value = _REPR_VALUES["quote"]
    needles = secret_text.build_needles([value])
    text = "it's " + json.dumps({"k": value})
    assert needles.mask(repr(text)) == repr("it's " + json.dumps({"k": "[secret]"}))


def test_json_of_a_repr_is_masked() -> None:
    value = _REPR_VALUES["both quotes"]
    needles = secret_text.build_needles([value])
    assert needles.mask(json.dumps(repr({"k": value}))) == json.dumps(repr({"k": "[secret]"}))
    # The value held both quote kinds, so the outer repr keeps its single quotes and escapes the inner ones.
    shown = "'{" + "\\'k\\': \\'[secret]\\'" + "}'"
    assert needles.mask(repr(repr({"k": value}))) == shown


@pytest.mark.parametrize("value", ['4"7', "4\\7", "4'\"7"])
def test_a_short_typed_value_is_masked_in_the_repr_of_json(value: str) -> None:
    needles = secret_text.Needles()
    needles.set_short([value])
    for levels in (1, 2, 3):
        text = repr(_json_levels({"cvv": value}, levels, True))
        assert needles.mask_short(text) == repr(_json_levels({"cvv": "[secret]"}, levels, True))
