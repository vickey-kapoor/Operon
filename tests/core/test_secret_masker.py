"""KAN-376: one masker for every place that hides secrets; the run log masks with it too."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import urllib.parse
from collections.abc import Iterator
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


def _break_one(monkeypatch: pytest.MonkeyPatch, name: str) -> dict[str, bool]:
    state = {"broken": True}
    real = vault.get_secret

    def flaky(secret_name: str):
        if secret_name == name and state["broken"]:
            raise vault.SecretError("could not read secret")
        return real(secret_name)

    monkeypatch.setattr(vault, "get_secret", flaky)
    return state


def test_an_unreadable_secret_withholds_the_log_line_and_the_gap_is_not_cached(
    vault_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vault.set_secret("a", "zq7Xk9pw")
    vault.set_secret("b", "mm4Tr8vb")
    state = _break_one(monkeypatch, "b")
    masker = secret_text.default_masker()
    masker._key = None  # a fresh cache for this test
    assert "withheld" in run_logging._redact_secrets("x zq7Xk9pw mm4Tr8vb")
    assert "withheld" in run_logging._redact_secrets("again zq7Xk9pw mm4Tr8vb")
    state["broken"] = False  # the read recovers, the vault files did not change
    assert run_logging._redact_secrets("x zq7Xk9pw mm4Tr8vb") == "x [secret] [secret]"


def test_the_webhook_path_skips_an_unreadable_value_but_caches_nothing(
    vault_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vault.set_secret("a", "zq7Xk9pw")
    vault.set_secret("b", "mm4Tr8vb")
    state = _break_one(monkeypatch, "b")
    masker = secret_text.Masker()
    lenient = secret_text.clean_text("zq7Xk9pw mm4Tr8vb", masker.needles(strict=False))
    assert lenient == "[secret] mm4Tr8vb"
    with pytest.raises(vault.SecretError):
        masker.mask("x")
    state["broken"] = False
    assert masker.mask("zq7Xk9pw mm4Tr8vb") == "[secret] [secret]"


def test_overlapping_secrets_never_reveal_more_than_a_longest_first_replace(
    vault_dir: Path,
) -> None:
    short, long_ = "ab", "bcdefgh"
    assert "cdefgh" not in vault.redact("abcdefgh", [short, long_])
    assert vault.redact("abcdefgh", [short, long_]) == "[secret]"
    vault.set_secret("s", short)
    vault.set_secret("l", long_)
    assert secret_text.Masker().mask("abcdefgh") == "[secret]"
    assert run_logging._redact_secrets("abcdefgh") == "[secret]"
    assert vault.redact({"k": ["abcdefgh xx"]}, [short, long_]) == {"k": ["[secret] xx"]}


def test_a_same_size_replacement_changes_the_vault_signature(vault_dir: Path) -> None:
    vault.set_secret("a", "zq7Xk9pw")
    before = vault.signature()
    vault.set_secret("a", "mm4Tr8vb")
    assert vault.signature() != before


def test_needles_and_masker_never_print_values(vault_dir: Path) -> None:
    vault.set_secret("a", "zq7Xk9pw")
    masker = secret_text.default_masker()
    masker.mask("x")
    assert "zq7Xk9pw" not in repr(masker) + repr(masker.needles())


def _oracle(values: list[str], text: str) -> None:
    import re

    covered = [False] * len(text)
    for v in values:
        for i in range(len(text)):
            if text.startswith(v, i):
                covered[i : i + len(v)] = [True] * len(v)
    needles = secret_text.Needles(values)
    needles.combined = re.compile("|".join(re.escape(v) for v in values))
    out = needles.mask(text)
    revealed = [c for c, hit in zip(text, covered, strict=True) if not hit]
    assert out.replace("[secret]", "") == "".join(revealed), (values, text, out)


def test_the_union_scan_matches_a_brute_force_oracle() -> None:
    import random

    _oracle(["aabaa"], "aabaaabaa")  # a large period: dropping the sporadic tails leaves `[secret]abaa`
    rng = random.Random(376)
    for _ in range(3000):
        values = list({"".join(rng.choice("ab") for _ in range(rng.randint(1, 12))) for _ in range(rng.randint(1, 3))})
        pieces = []
        for _ in range(rng.randint(0, 8)):
            v = rng.choice(values)
            cut = rng.randint(0, len(v))
            pieces.append(rng.choice([v, v[:cut], v[cut:], rng.choice("abc")]))
        _oracle(values, "".join(pieces))


def test_overlapping_encoded_copies_of_a_periodic_value_are_masked() -> None:
    needles = secret_text.build_needles(["a" * 6])
    text = "x%61%61&#97;%61a&#97;ay"  # seven a's in mixed forms: copies at 0 and 1 overlap
    assert needles.mask(text) == "x[secret]y"
    needles = secret_text.build_needles(["aa"])
    assert needles.mask("%61%61%61") == "[secret]"  # three copies of a: the middle pair overlaps


def test_a_periodic_value_in_a_long_text_is_masked_in_linear_time() -> None:
    def needles(length: int, start: int) -> secret_text.Needles:
        return secret_text.build_needles(["a" * length] + ["a" * (start + i) for i in range(20)])

    # The old overlapping find loop costs text length times value length, so growing only the text looks linear for it
    # too (measured 2.22x for a doubled text, against 2.02x now). Growing both by 4 gave 13 to 14x against 3.9x.
    sizes = {"small": (needles(1250, 1000), "a" * 25_000), "large": (needles(5000, 4000), "a" * 100_000)}
    best = {name: float("inf") for name in sizes}
    for _ in range(3):  # CPU time, lowest of up to three tries: a busy machine does not count
        for name, (stored, text) in sizes.items():
            start = time.process_time()
            assert stored.mask(text) == "[secret]"
            best[name] = min(best[name], time.process_time() - start)
        if best["large"] < 8 * best["small"] and best["large"] < 3.0:
            break
    shown = f"CPU seconds: small {best['small']:.3f}, large {best['large']:.3f}"
    assert best["large"] < 8 * best["small"], shown  # linear is 4x, the old loop 16x
    assert best["large"] < 3.0, shown


def test_a_same_size_replacement_in_one_mtime_tick_still_changes_the_signature(
    vault_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    from types import SimpleNamespace

    vault.set_secret("a", "zq7Xk9pw")
    real_scandir = os.scandir

    class _Entry:
        def __init__(self, entry: os.DirEntry[str]) -> None:
            self.name = entry.name
            real = entry.stat()
            # as Windows reports: the same mtime, size and ctime on both calls and no inode, so only the content differs
            self._stat = SimpleNamespace(
                st_mtime_ns=1, st_size=real.st_size, st_ino=0, st_ctime_ns=7
            )

        def stat(self) -> object:
            return self._stat

    class _Scan:
        def __init__(self, path: str) -> None:
            self._inner = real_scandir(path)

        def __enter__(self) -> list[_Entry]:
            return [_Entry(e) for e in self._inner.__enter__()]

        def __exit__(self, *exc: object) -> None:
            self._inner.__exit__(*exc)

    monkeypatch.setattr(os, "scandir", _Scan)
    before = vault.signature()
    vault.set_secret("a", "mm4Tr8vb")  # os.replace: a new inode
    assert vault.signature() != before


def test_a_read_error_during_the_signature_is_a_change_not_a_stale_hit(
    vault_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vault.set_secret("aaa", "zq7Xk9pw")
    masker = secret_text.Masker()
    assert masker.mask("x zq7Xk9pw mm4Tr8vb") == "x [secret] mm4Tr8vb"  # cached for the one-secret vault
    vault.set_secret("zzz", "mm4Tr8vb")  # sorts last
    real = Path.read_bytes
    failed: list[int] = []

    def flaky(self: Path) -> bytes:
        if self.name.startswith("zzz") and not failed:
            failed.append(1)
            raise PermissionError("sharing violation")
        return real(self)

    monkeypatch.setattr(Path, "read_bytes", flaky)
    assert masker.mask("x zq7Xk9pw mm4Tr8vb") == "x [secret] [secret]"  # never the stale needles, never in clear
    assert failed


def test_a_listing_that_fails_part_way_is_a_change_not_a_stale_hit(
    vault_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vault.set_secret("aaa", "zq7Xk9pw")
    masker = secret_text.Masker()
    assert masker.mask("x zq7Xk9pw mm4Tr8vb") == "x [secret] mm4Tr8vb"  # cached for the one-secret vault
    vault.set_secret("zzz", "mm4Tr8vb")  # sorts last
    real_scandir = os.scandir

    class _BrokenListing:
        """Lists the entries before "zzz", then fails as readdir can (EIO)."""

        def __init__(self, path: str | os.PathLike[str]) -> None:
            self._inner = real_scandir(path)

        def __enter__(self) -> "_BrokenListing":
            return self

        def __exit__(self, *exc: object) -> None:
            self._inner.close()

        def __iter__(self) -> Iterator[os.DirEntry[str]]:
            for entry in sorted(self._inner, key=lambda e: e.name):
                if entry.name.startswith("zzz"):
                    raise OSError(5, "Input/output error")
                yield entry

    monkeypatch.setattr(vault.os, "scandir", _BrokenListing)
    # The partial listing is not the cached key, and the strict rebuild cannot list the vault either: it fails closed.
    with pytest.raises(vault.SecretError):
        masker.mask("x zq7Xk9pw mm4Tr8vb")
    record = logging.LogRecord("operon", logging.INFO, __file__, 1, "x zq7Xk9pw mm4Tr8vb", None, None)
    assert "mm4Tr8vb" not in run_logging._redact_secrets(record.getMessage())  # the run log withholds the line


def test_a_persistently_unreadable_secret_file_withholds_every_line(
    vault_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vault.set_secret("aaa", "zq7Xk9pw")
    vault.set_secret("zzz", "mm4Tr8vb")
    real = Path.read_bytes

    def broken(self: Path) -> bytes:
        if self.name.startswith("zzz"):
            raise PermissionError("locked")
        return real(self)

    monkeypatch.setattr(Path, "read_bytes", broken)
    masker = secret_text.default_masker()
    masker._key = None
    for _ in range(3):
        assert "withheld" in run_logging._redact_secrets("x zq7Xk9pw mm4Tr8vb")


def test_saved_json_keeps_a_placeholder_when_a_stored_value_is_the_word_secret(vault_dir: Path) -> None:
    word = "sec" + "ret"
    vault.set_secret("BANK", word)
    action = {"action_type": "type", "text": "{{secret:BANK}} " + word}
    saved = json.loads(secret_text.saved_json(action))
    assert saved["text"] == "{{secret:BANK}} [secret]"
    assert vault.action_uses_secret(saved)


def _log_stream(path: Path) -> run_logging.MaskedLogStream:
    return run_logging.MaskedLogStream(path.open("w", encoding="utf-8", buffering=1))


def test_the_log_stream_masks_a_secret_split_over_writes_and_lines(vault_dir: Path) -> None:
    vault.set_secret("a", "zq7Xk9pw")
    vault.set_secret("b", "mm4Tr8\nvbQ2ws")
    path = vault_dir / "out.log"
    stream = _log_stream(path)
    assert stream.write("one zq7X") == 8
    stream.flush()
    assert path.read_text(encoding="utf-8") == ""  # an unfinished line is never flushed out
    stream.write("k9pw\n")
    stream.write("two mm4Tr8\nvbQ2ws\n")
    stream.write("last zq7Xk9pw")
    stream.close()
    stream.close()
    assert path.read_text(encoding="utf-8") == "one [secret]\ntwo [secret]\nlast [secret]\n"
    with pytest.raises(OSError):
        stream.fileno()


def test_the_log_stream_masks_a_secret_written_one_line_at_a_time(vault_dir: Path) -> None:
    vault.set_secret("b", "mm4Tr8\nvbQ2ws\nkk7Lp3")
    path = vault_dir / "out.log"
    stream = _log_stream(path)
    for line in ("note: mm4Tr8", "vbQ2ws", "kk7Lp3", "after"):
        stream.write(line + "\n")
    assert path.read_text(encoding="utf-8") == "note: [secret]\nafter\n"
    stream.write("mm4Tr8\n")
    stream.write("something else\n")  # not the value after all: nothing is lost
    assert path.read_text(encoding="utf-8").endswith("mm4Tr8\nsomething else\n")
    stream.close()


def test_the_log_stream_keeps_two_threads_unfinished_lines_apart(vault_dir: Path) -> None:
    path = vault_dir / "out.log"
    stream = _log_stream(path)
    stream.write("first ")
    other = threading.Thread(target=lambda: (stream.write("second "), stream.write("thread\n")))
    other.start()
    other.join()
    stream.write("thread\n")
    stream.close()
    assert path.read_text(encoding="utf-8") == "second thread\nfirst thread\n"


@pytest.mark.parametrize("through", ["saved_json", "stream"])
@pytest.mark.parametrize("inside", ["secret_needles", "signature"])
def test_a_line_logged_while_the_needles_are_read_does_not_hang(
    vault_dir: Path, monkeypatch: pytest.MonkeyPatch, inside: str, through: str
) -> None:
    vault.set_secret("a", "zq7Xk9pw")
    monkeypatch.setattr(secret_text, "_MASKER", secret_text.Masker())  # nothing cached; a hang keeps its own lock
    path = vault_dir / "out.log"
    stream = _log_stream(path)
    module = secret_text if inside == "secret_needles" else vault
    real = getattr(module, inside)

    def logs_first(*args, **kwargs):
        stream.write("from inside the masker\n")
        return real(*args, **kwargs)

    monkeypatch.setattr(module, inside, logs_first)
    saved: list[str] = []

    def outer() -> None:
        if through == "saved_json":
            saved.append(json.loads(secret_text.saved_json({"text": "outer zq7Xk9pw"}))["text"])
        else:
            stream.write("outer zq7Xk9pw\n")

    thread = threading.Thread(target=outer, daemon=True)
    thread.start()
    thread.join(10)
    assert not thread.is_alive()
    stream.close()
    withheld = "[log line withheld: the secret vault could not be read]\n"
    if through == "saved_json":
        assert saved == ["outer [secret]"]
        assert path.read_text(encoding="utf-8") == withheld
    else:
        assert path.read_text(encoding="utf-8") == withheld + "outer [secret]\n"


def test_a_secret_written_where_a_placeholder_name_goes_is_masked(vault_dir: Path) -> None:
    value = "hunter" + "2x"
    vault.set_secret("BANK", value)
    action = {"action_type": "type", "text": "{{secret:" + value + "}} {{ secret:BANK }} {{secret:}}"}
    saved = json.loads(secret_text.saved_json(action))
    assert saved["text"] == "{{secret:[secret]}} {{ secret:BANK }} {{secret:}}"
    assert vault.action_uses_secret(saved)


# -- a value too long for one encoded pattern (KAN-464) ------------------------------------


def _mixed(text: str) -> str:
    """``text`` as no single encoder writes it: entities and percent forms in turn."""
    forms = (lambda c: f"&#{ord(c)};", lambda c: f"%{ord(c):02X}", lambda c: c)
    return "".join(forms[i % 3](c) for i, c in enumerate(text))


@pytest.mark.parametrize("length", [1025, 2048, 5003])
def test_a_mixed_encoded_copy_of_a_long_value_is_masked(length: int) -> None:
    value = "".join(f"{i:05d}" for i in range(length // 5 + 1))[:length]
    needles = secret_text.build_needles([value])

    masked = needles.mask("see " + _mixed(value) + " end")

    assert masked.startswith("see [secret]") and masked.endswith("[secret] end")
    assert masked.replace("[secret]", "") == "see  end"


def test_the_pieces_of_a_long_value_leave_short_ordinary_text_alone() -> None:
    value = "".join(f"{i:05d}" for i in range(206))  # 1,030 characters: the rest after one piece is 6
    needles = secret_text.build_needles([value])
    ordinary = "order " + value[-6:] + " and " + value[:40]

    assert needles.mask(ordinary) == ordinary


def test_masking_with_a_long_value_stays_fast() -> None:
    value = "".join(f"{i:05d}" for i in range(4000))  # 20,000 characters
    needles = secret_text.build_needles([value])
    text = "0001 plain words &#48; %30 " * 8_000

    start = time.process_time()
    needles.mask(text)

    assert time.process_time() - start < 10


ODD_GAPS = ["  ", "\t", "\n", " \r\n ", "\u00a0"]


@pytest.mark.parametrize("gap", ODD_GAPS)
def test_a_secret_with_odd_spacing_is_masked_after_the_spaces_are_joined(vault_dir: Path, gap: str) -> None:
    from operon.agent.done_check import done_check_prompt
    from operon.agent.intent_check import build_prompt
    from operon.agent.structure.runner import _clean

    value = f"correct{gap}horse"
    vault.set_secret("pw", value)
    said = f"log in with {value} now"
    joined = " ".join(said.split())

    texts = [
        said,
        joined,
        urllib.parse.quote(joined),
        urllib.parse.quote_plus(joined),
        build_prompt(said, "click", [said]),
        done_check_prompt("log in", said),
        _clean(said, 200),
    ]
    for text in texts:
        saved = secret_text.saved_text(text)
        assert "horse" not in saved and "[secret]" in saved, text
    assert json.loads(secret_text.saved_json({"said": joined})) == {"said": "log in with [secret] now"}


@pytest.mark.parametrize("edge", ["  {}", "{}\n", "\t{} "])
def test_a_secret_with_outer_spaces_is_masked_where_joining_dropped_them(edge: str) -> None:
    value = edge.format("zq7Xk9pw")

    assert secret_text.build_needles([value]).mask("zq7Xk9pw") == "[secret]"


def test_a_short_joined_form_leaves_ordinary_text_alone() -> None:
    needles = secret_text.build_needles(["a  b"])

    assert needles.mask("a big a b") == "a big a b"
    assert needles.mask("x a  b") == "x [secret]"  # as it was stored it is still masked


def test_a_secret_with_plain_spacing_gets_no_extra_needles() -> None:
    value = "correct horse"

    assert list(secret_text._with_joined_spaces([value])) == [value]
