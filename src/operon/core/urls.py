"""Which URLs the agent may open (KAN-191), and which site a link names (KAN-209).

A page the agent opens renders in the model's own screenshots, so a ``file:`` URL would let a
malicious page steer the model into reading local files. Only plain web links are allowed.
This is a hard refusal, separate from the trust gate (whose DENY means "ask a person").

The allowlist, the password filler and ``http_get`` share :func:`parse_web_url`. It follows the
WHATWG basic URL parser for ``http`` and ``https`` (a backslash is a slash, so
``https://evil.com\\@good.com/`` is host ``evil.com``), then refuses a host that is not a clear
site: empty, a leading or trailing dot, or an empty label (``..``).
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx
import idna

WEB_SCHEMES = frozenset({"http", "https"})
_DEFAULT_PORT = {"http": 80, "https": 443}

# Forbidden domain code points, plus every other C0 control (WHATWG lists only NUL/TAB/LF/CR).
_FORBIDDEN_DOMAIN = frozenset(
    map(chr, (*range(0x21), 0x23, 0x25, 0x2F, 0x3A, 0x3C, 0x3E, 0x3F, 0x40, 0x5B, 0x5C, 0x5D, 0x5E, 0x7C, 0x7F))
)

# Bytes percent-encoded on top of C0 controls and non-ASCII (URL standard percent-encode sets).
_QUERY_EXTRA = frozenset({0x20, 0x22, 0x23, 0x3C, 0x3E})
_SPECIAL_QUERY_EXTRA = _QUERY_EXTRA | frozenset({0x27})
_PATH_EXTRA = _QUERY_EXTRA | frozenset({0x3F, 0x60, 0x7B, 0x7D})
_USERINFO_EXTRA = _PATH_EXTRA | frozenset({0x2F, 0x3A, 0x3B, 0x3D, 0x40, 0x5B, 0x5C, 0x5D, 0x5E, 0x7C})
_FRAGMENT_EXTRA = frozenset({0x20, 0x22, 0x3C, 0x3E, 0x60})
_HEX = "0123456789abcdefABCDEF"


@dataclass(frozen=True)
class WebURL:
    """An ``http``/``https`` URL, or an empty scheme when this is not one.

    ``host`` is the clear site name (no brackets, no trailing DNS-root dot), or None when the
    site cannot be read. ``href`` is a serialization whose host is that site.
    """

    scheme: str
    host: str | None
    href: str | None
    # Name passed to DNS and put in the request. A single trailing dot is kept here
    # (an absolute DNS name) and dropped from ``host``, which the allowlist compares.
    network_host: str | None = None


def parse_web_url(url: str) -> WebURL:
    """Parse ``url`` with no base URL. Non-http(s) yields an empty scheme and no host."""
    if not isinstance(url, str):
        return WebURL("", None, None)
    cleaned = _preprocess(url)
    split = _split_scheme(cleaned)
    if split is None:
        return WebURL("", None, None)
    scheme, start = split
    if scheme not in WEB_SCHEMES:
        return WebURL("", None, None)
    return _Parser(cleaned, scheme, start).parse()


def site_of(url: str | None) -> str | None:
    """The clear site name of ``url``, or None (also for None and for an empty url)."""
    return parse_web_url(url).host if url else None


def transport_host(url: str | None) -> str | None:
    """The host of ``url`` only when the WHATWG parse and the HTTPX parse agree on it.

    HTTPX is what Operon's own clients connect with. A URL such as ``http://localhost\\@evil.example/``
    reads as ``localhost`` here and connects to ``evil.example`` there, so a caller that decides
    where something sensitive may go uses this and gets None for any URL the two read differently
    (scheme, host or port; a default port counts as the scheme's own)."""
    if not url:
        return None
    web = parse_web_url(url)
    if web.host is None:
        return None
    try:
        parsed = httpx.URL(url)
    except (httpx.InvalidURL, ValueError):
        return None
    if parsed.scheme != web.scheme:
        return None
    host = parsed.host.strip("[]").lower()
    if host != web.host.lower():
        return None
    try:
        web_port = urlparse(web.href or "").port
    except ValueError:
        return None
    if (web_port or _DEFAULT_PORT[web.scheme]) != (parsed.port or _DEFAULT_PORT[parsed.scheme]):
        return None
    return web.host


def site_matches(host: str, domain: str) -> bool:
    """True when ``host`` is ``domain`` or a subdomain of it (``a.example.com`` of ``example.com``).

    Both are clear site names (``site_of`` / ``canonical_site``), so no case or dot folding here."""
    return host == domain or host.endswith("." + domain)


def unicode_site(name: str) -> str | None:
    """The Unicode spelling of an ASCII site, when it differs, so a task can name the host that way."""
    try:
        text = idna.decode(name)
    except (idna.IDNAError, UnicodeError):
        return None
    folded = text.lower()
    if folded == name:
        return None
    return folded


def canonical_site(name: str) -> str | None:
    """The clear site of a bare allowlist entry or host, or None.

    Names that are empty or contain ``/``, ``?``, ``#``, ``\\`` or ``://`` are rejected. A value
    with ``:`` that is not already bracketed is tried as an IPv6 address first.
    """
    if not isinstance(name, str) or name == "" or any(char in name for char in "/?#\\") or "://" in name:
        return None
    if ":" in name and not name.startswith("["):
        bracketed = parse_web_url("http://[" + name + "]")
        if bracketed.host is not None:
            return bracketed.host
    return parse_web_url("http://" + name).host


def _scheme(url: str) -> str:
    try:
        return urlparse(url.strip()).scheme.lower()
    except ValueError:
        return ""


def is_web_url(url: str) -> bool:
    """True only for an ``http`` or ``https`` URL whose site can be read clearly."""
    return parse_web_url(url).host is not None


def web_url_refusal(url: str, what: str = "navigate") -> str:
    """The message for a refused URL. Names the scheme only, never the full URL."""
    scheme = _scheme(url)
    shown = f"{scheme}:" if scheme else "no scheme"
    return f"{what} blocked: only http and https links can be opened (got '{shown}')"


def _preprocess(url: str) -> str:
    """Strip leading and trailing C0 controls and spaces, then drop tab, LF and CR anywhere."""
    start = 0
    end = len(url)
    while start < end and ord(url[start]) <= 0x20:
        start += 1
    while end > start and ord(url[end - 1]) <= 0x20:
        end -= 1
    return url[start:end].translate({9: None, 10: None, 13: None})


def _split_scheme(url: str) -> tuple[str, int] | None:
    if not url or not url[0].isascii() or not url[0].isalpha():
        return None
    index = 0
    while index < len(url) and url[index].isascii() and (url[index].isalnum() or url[index] in "+-."):
        index += 1
    if index >= len(url) or url[index] != ":":
        return None
    return url[:index].lower(), index + 1


def _percent_encode(text: str, extra: frozenset[int]) -> str:
    """UTF-8 percent-encode ``text`` using the C0 set plus ``extra`` (uppercase hex)."""
    try:
        raw = text.encode("utf-8")
    except UnicodeEncodeError:
        raw = text.encode("utf-8", errors="surrogatepass")
    parts: list[str] = []
    for byte in raw:
        if byte < 0x20 or byte > 0x7E or byte in extra:
            parts.append(f"%{byte:02X}")
        else:
            parts.append(chr(byte))
    return "".join(parts)


def _percent_decode(text: str) -> str:
    """UTF-8 decode the percent-decoding of the UTF-8 encoding of ``text`` (invalid bytes become U+FFFD)."""
    data = text.encode("utf-8", errors="surrogatepass")
    out = bytearray()
    index = 0
    while index < len(data):
        if (
            data[index] == 0x25
            and index + 2 < len(data)
            and chr(data[index + 1]) in _HEX
            and chr(data[index + 2]) in _HEX
        ):
            out.append(int(data[index + 1 : index + 3], 16))
            index += 3
        else:
            out.append(data[index])
            index += 1
    return out.decode("utf-8", errors="replace")


def _forbidden(text: str) -> bool:
    return any(char in _FORBIDDEN_DOMAIN for char in text)


def _parse_ipv4_number(part: str) -> int | None:
    """One IPv4 part: ``0x`` hex, a leading ``0`` octal, otherwise decimal. Empty after the prefix is 0."""
    if part == "":
        return None
    radix = 10
    digits = part
    if len(part) >= 2 and part[0] == "0" and part[1] in "xX":
        radix = 16
        digits = part[2:]
    elif len(part) >= 2 and part[0] == "0":
        radix = 8
        digits = part[1:]
    if digits == "":
        return 0
    alphabet = {16: "0123456789abcdef", 8: "01234567", 10: "0123456789"}[radix]
    # 2**32 - 1 is the largest value an IPv4 address can hold. Past that, keep scanning
    # digits (so a letter still means "not a number") without building a giant integer.
    value = 0
    overflow = False
    for char in digits.lower():
        pos = alphabet.find(char)
        if pos < 0:
            return None
        if not overflow:
            value = value * radix + pos
            if value > 0xFFFFFFFF:
                overflow = True
    return 0xFFFFFFFF + 1 if overflow else value


def _ipv4_to_int(text: str) -> int | None:
    """WHATWG IPv4 parser. A trailing dot is one empty part and is dropped when more parts remain."""
    parts = text.split(".")
    if parts and parts[-1] == "" and len(parts) > 1:
        parts.pop()
    if not parts or len(parts) > 4:
        return None
    numbers: list[int] = []
    for part in parts:
        number = _parse_ipv4_number(part)
        if number is None:
            return None
        numbers.append(number)
    for number in numbers[:-1]:
        if number > 255:
            return None
    if numbers[-1] >= 256 ** (5 - len(numbers)):
        return None
    value = numbers[-1]
    for index, number in enumerate(numbers[:-1]):
        value += number * (256 ** (3 - index))
    return value


def ipv4_literal(host: str) -> int | None:
    """The IPv4 address a host spells out, as a browser reads it (decimal, hex, octal, fewer than four
    parts), or None for a name."""
    return _ipv4_to_int(host) if _ends_in_a_number(host.lower()) else None


def _serialize_ipv4(value: int) -> str:
    return ".".join(str((value >> shift) & 0xFF) for shift in (24, 16, 8, 0))


def _ends_in_a_number(domain: str) -> bool:
    parts = domain.split(".")
    if parts[-1] == "":
        if len(parts) == 1:
            return False
        parts.pop()
    if not parts:
        return False
    last = parts[-1]
    if last != "" and last.isdigit():
        return True
    return _parse_ipv4_number(last) is not None


def _parse_ipv6(text: str) -> list[int] | None:
    """WHATWG IPv6 parser: eight 16-bit pieces, or None."""
    address = [0] * 8
    piece_index = 0
    compress: int | None = None
    index = 0
    length = len(text)
    if text.startswith(":"):
        if not text.startswith("::"):
            return None
        index = 2
        piece_index = 1
        compress = 1
    while index < length:
        if piece_index == 8:
            return None
        if text[index] == ":":
            if compress is not None:
                return None
            index += 1
            piece_index += 1
            compress = piece_index
            continue
        value = 0
        hex_len = 0
        while hex_len < 4 and index < length and text[index] in _HEX:
            value = value * 16 + int(text[index], 16)
            index += 1
            hex_len += 1
        if index < length and text[index] == ".":
            if hex_len == 0 or piece_index > 6:
                return None
            ipv4 = _ipv4_to_int(text[index - hex_len :])
            if ipv4 is None:
                return None
            address[piece_index] = ipv4 >> 16
            address[piece_index + 1] = ipv4 & 0xFFFF
            piece_index += 2
            break
        if hex_len == 0:
            return None
        address[piece_index] = value
        piece_index += 1
        if index < length and text[index] == ":":
            index += 1
            if index >= length:
                return None
        elif index < length:
            return None
    if compress is not None:
        swaps = piece_index - compress
        cursor = 7
        while cursor != 0 and swaps > 0:
            source = compress + swaps - 1
            address[cursor], address[source] = address[source], address[cursor]
            cursor -= 1
            swaps -= 1
    elif piece_index != 8:
        return None
    return address


def _serialize_ipv6(pieces: list[int]) -> str:
    """Lowercase hex, compressing the first longest run of at least two zeros."""
    best_start = -1
    best_len = 0
    index = 0
    while index < 8:
        if pieces[index] == 0:
            end = index
            while end < 8 and pieces[end] == 0:
                end += 1
            if end - index > best_len:
                best_start = index
                best_len = end - index
            index = end
        else:
            index += 1
    compress = best_start if best_len >= 2 else None
    output = ""
    ignore0 = False
    for piece_index, piece in enumerate(pieces):
        if ignore0 and piece == 0:
            continue
        if ignore0:
            ignore0 = False
        if compress is not None and piece_index == compress:
            output += "::" if piece_index == 0 else ":"
            ignore0 = True
            continue
        output += format(piece, "x")
        if piece_index != 7:
            output += ":"
    return output


def _parse_host(text: str) -> tuple[str, str] | None:
    """``(host, kind)`` with kind ``ipv4``, ``ipv6`` or ``domain``, or None."""
    if text.startswith("["):
        if not text.endswith("]"):
            return None
        pieces = _parse_ipv6(text[1:-1])
        if pieces is None:
            return None
        return _serialize_ipv6(pieces), "ipv6"
    domain = _percent_decode(text)
    if _forbidden(domain):
        return None
    ascii_domain = domain.lower() if domain.isascii() else _domain_to_ascii(domain)
    if ascii_domain is None:
        return None
    if _ends_in_a_number(ascii_domain):
        ipv4 = _ipv4_to_int(ascii_domain)
        if ipv4 is None:
            return None
        return _serialize_ipv4(ipv4), "ipv4"
    return ascii_domain, "domain"


# UTS #46 label separators besides ".". Mapped before a per-label fallback so a
# symbol and a deviation character (ß) are not punycoded as one IDNA2003 label.
_LABEL_SEPARATORS = str.maketrans({"\u3002": ".", "\uff0e": ".", "\uff61": "."})
# WHATWG domain to ASCII sets CheckHyphens false. These are the errors that check raises.
_BROWSER_HYPHEN = frozenset({"hyphen_3_4", "hyphen_start_end"})


def _browser_label_fallback(exc: BaseException) -> bool:
    """True when Chrome would still punycode a label this library rejects."""
    return isinstance(exc, idna.InvalidCodepoint) or getattr(exc, "code", None) in _BROWSER_HYPHEN


def _domain_to_ascii(domain: str) -> str | None:
    """The ASCII host Chrome uses.

    The whole name goes through nontransitional UTS #46. When that rejects a symbol Chrome
    still punycodes, each label is mapped on its own and only the rejected symbol is kept,
    so a deviation character such as ß in another label stays ``xn--zca`` and is not rewritten to ``ss``.
    """
    try:
        encoded = idna.encode(domain, uts46=True, std3_rules=False)
    except idna.IDNAError as exc:
        if not _browser_label_fallback(exc):
            return None
        labels = []
        for label in domain.translate(_LABEL_SEPARATORS).split("."):
            encoded_label = _encode_label(label)
            if encoded_label is None:
                return None
            labels.append(encoded_label)
        encoded = ".".join(labels).encode("ascii")
    except UnicodeError:
        return None
    try:
        ascii_domain = encoded.decode("ascii")
    except UnicodeError:
        return None
    if _forbidden(ascii_domain):
        return None
    return ascii_domain


def _encode_label(label: str) -> str | None:
    """One label as Chrome would punycode it, or None when the label cannot be read."""
    if label == "":
        return ""
    try:
        return idna.encode(label, uts46=True, std3_rules=False).decode("ascii")
    except idna.IDNAError as exc:
        if not _browser_label_fallback(exc):
            return None
        mapped = _map_keeping_symbols(label)
        if mapped is None:
            return None
        if mapped.isascii():
            if _forbidden(mapped):
                return None
            return mapped.lower()
        try:
            puny = mapped.encode("punycode").decode("ascii")
        except UnicodeError:
            return None
        if puny == "" or not puny.isascii():
            return None
        return "xn--" + puny
    except UnicodeError:
        return None


def _map_keeping_symbols(label: str) -> str | None:
    """UTS #46 map of ``label``. A symbol the table rejects is kept when the IDNA codec can punycode it."""
    parts: list[str] = []
    for char in label:
        if char in _FORBIDDEN_DOMAIN:
            return None
        try:
            parts.append(idna.uts46_remap(char, std3_rules=False))
        except idna.InvalidCodepoint:
            try:
                char.encode("idna")
            except UnicodeError:
                return None
            parts.append(char)
        except idna.IDNAError:
            return None
    mapped = unicodedata.normalize("NFC", "".join(parts))
    if _forbidden(mapped):
        return None
    return mapped


def _port_number(digits: str) -> int | None:
    """A port in 0..65535, or None. Leading zeros are not significant, and a long digit string never raises."""
    stripped = digits.lstrip("0")
    if stripped == "":
        return 0
    # 65535 is the largest 5-digit value that can be in range; 6 or more significant digits cannot.
    if len(stripped) > 5:
        return None
    port = int(stripped, 10)
    if port > 65535:
        return None
    return port


def _clear_site(host: str, kind: str) -> str | None:
    """Drop one trailing DNS-root dot, then refuse an empty label. IPv4 and IPv6 are already normal."""
    if kind == "domain":
        if host.endswith(".") and not host.endswith(".."):
            host = host[:-1]
        if host == "" or host.startswith(".") or host.endswith(".") or ".." in host:
            return None
    return host or None


def _is_single_dot(segment: str) -> bool:
    return segment == "." or segment.lower() == "%2e"


def _is_double_dot(segment: str) -> bool:
    return segment.lower() in {"..", ".%2e", "%2e.", "%2e%2e"}


class _Parser:
    """WHATWG basic URL parser for one absolute http(s) URL (no base)."""

    def __init__(self, text: str, scheme: str, start: int) -> None:
        self.text = text
        self.length = len(text)
        self.index = start
        self.scheme = scheme
        self.state = "slashes"
        self._chars: list[str] = []
        self.at_sign_seen = False
        self.password_token_seen = False
        self.inside_brackets = False
        self._user: list[str] = []
        self._pass: list[str] = []
        self.host = ""
        self.kind = ""
        self.port: int | None = None
        self.path: list[str] = []
        self.query: str | None = None
        self.fragment: str | None = None
        self.failed = False

    def _char(self) -> str:
        return self.text[self.index] if self.index < self.length else ""

    def parse(self) -> WebURL:
        # Each input character is handled a handful of times (authority is re-read as the host).
        # A pointer bug must fail the URL, not spin.
        for _ in range(self.length * 8 + 32):
            if self.index > self.length:
                break
            if self._step():
                break
        else:
            self.failed = True
        if self.failed or not self.host:
            return WebURL(self.scheme, None, None)
        site = _clear_site(self.host, self.kind)
        if site is None:
            return WebURL(self.scheme, None, None)
        # One trailing dot is the DNS root. The allowlist sees the name without it;
        # the request keeps it so a search domain cannot answer for the short name.
        dotted = self.kind == "domain" and self.host.endswith(".") and not self.host.endswith("..")
        network = self.host if dotted else site
        return WebURL(self.scheme, site, self._href(network), network)

    def _text(self) -> str:
        return "".join(self._chars)

    def _clear(self) -> str:
        text = self._text()
        self._chars.clear()
        return text

    def _step(self) -> bool:
        char = self._char()
        done = self._handle(char)
        self.index += 1
        return done

    def _handle(self, char: str) -> bool:
        state = self.state
        if state == "slashes":
            if char == "/" and self.index + 1 < self.length and self.text[self.index + 1] == "/":
                self.state = "ignore_slashes"
                self.index += 1
            else:
                self.state = "ignore_slashes"
                self.index -= 1
            return False
        if state == "ignore_slashes":
            if char not in {"/", "\\"}:
                self.state = "authority"
                self.index -= 1
            return False
        if state == "authority":
            return self._authority(char)
        if state == "host":
            return self._host(char)
        if state == "port":
            return self._port(char)
        if state == "path_start":
            self.state = "path"
            if char not in {"/", "\\"}:
                self.index -= 1
            return False
        if state == "path":
            return self._path(char)
        if state == "query":
            return self._query(char)
        if state == "fragment":
            return self._fragment(char)
        self.failed = True
        return True

    def _authority(self, char: str) -> bool:
        if char == "@":
            if self.at_sign_seen:
                self._chars[:0] = list("%40")
            self.at_sign_seen = True
            for code in self._clear():
                if code == ":" and not self.password_token_seen:
                    self.password_token_seen = True
                    continue
                encoded = _percent_encode(code, _USERINFO_EXTRA)
                if self.password_token_seen:
                    self._pass.append(encoded)
                else:
                    self._user.append(encoded)
            return False
        if char in {"", "/", "?", "#", "\\"}:
            if self.at_sign_seen and not self._chars:
                self.failed = True
                return True
            self.index -= len(self._chars) + 1
            self._chars.clear()
            self.state = "host"
            return False
        self._chars.append(char)
        return False

    def _host(self, char: str) -> bool:
        if char == ":" and not self.inside_brackets:
            if not self._chars:
                self.failed = True
                return True
            return self._finish_host("port")
        if char in {"", "/", "?", "#", "\\"}:
            if not self._chars:
                self.failed = True
                return True
            self.index -= 1
            return self._finish_host("path_start")
        if char == "[":
            self.inside_brackets = True
        elif char == "]":
            self.inside_brackets = False
        self._chars.append(char)
        return False

    def _finish_host(self, next_state: str) -> bool:
        parsed = _parse_host(self._clear())
        if parsed is None:
            self.failed = True
            return True
        self.host, self.kind = parsed
        self.state = next_state
        return False

    def _port(self, char: str) -> bool:
        if char.isascii() and char.isdigit():
            self._chars.append(char)
            # Collapse a run of zeros so a multi-thousand-digit port cannot grow without bound.
            if len(self._chars) > 32:
                text = "".join(self._chars).lstrip("0") or "0"
                self._chars = list(text)
                if len(self._chars) > 5:
                    self.failed = True
                    return True
            return False
        if char in {"", "/", "?", "#", "\\"}:
            if self._chars:
                port = _port_number(self._clear())
                if port is None:
                    self.failed = True
                    return True
                self.port = None if port == _DEFAULT_PORT[self.scheme] else port
            self.state = "path_start"
            self.index -= 1
            return False
        self.failed = True
        return True

    def _path(self, char: str) -> bool:
        if char in {"", "/", "\\", "?", "#"}:
            segment = self._clear()
            if _is_double_dot(segment):
                if self.path:
                    self.path.pop()
                if char not in {"/", "\\"}:
                    self.path.append("")
            elif _is_single_dot(segment):
                if char not in {"/", "\\"}:
                    self.path.append("")
            else:
                self.path.append(segment)
            if char == "?":
                self.state = "query"
                return False
            if char == "#":
                self.state = "fragment"
                return False
            return char == ""
        self._chars.append(_percent_encode(char, _PATH_EXTRA))
        return False

    def _query(self, char: str) -> bool:
        if char in {"", "#"}:
            self.query = _percent_encode(self._clear(), _SPECIAL_QUERY_EXTRA)
            if char == "#":
                self.state = "fragment"
                return False
            return True
        self._chars.append(char)
        return False

    def _fragment(self, char: str) -> bool:
        if char == "":
            self.fragment = _percent_encode(self._clear(), _FRAGMENT_EXTRA)
            return True
        self._chars.append(char)
        return False

    def _href(self, site: str) -> str:
        output = self.scheme + "://"
        username = "".join(self._user)
        password = "".join(self._pass)
        if username or password:
            output += username
            if password:
                output += ":" + password
            output += "@"
        output += "[" + site + "]" if self.kind == "ipv6" else site
        if self.port is not None:
            output += ":" + str(self.port)
        if not self.path:
            output += "/"
        else:
            for segment in self.path:
                output += "/" + segment
        if self.query is not None:
            output += "?" + self.query
        if self.fragment is not None:
            output += "#" + self.fragment
        return output
