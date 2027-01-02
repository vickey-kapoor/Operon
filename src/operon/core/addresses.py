"""Which network addresses Operon may reach (KAN-356).

``http_get`` opens public addresses only. The browser does the same unless
``OPERON_BROWSER_ALLOW_PRIVATE`` is on, and never opens a cloud-metadata address. A host is judged by every
address it resolves to, and a caller that connects uses one of the judged addresses.
"""

from __future__ import annotations

import asyncio
import ipaddress
import socket

from operon.core.settings import get_settings
from operon.core.urls import ipv4_literal, parse_web_url

Address = ipaddress.IPv4Address | ipaddress.IPv6Address

METADATA = "metadata"
PRIVATE = "private"
PUBLIC = "public"

ALLOW_SETTING = "OPERON_BROWSER_ALLOW_PRIVATE"

# Cloud-metadata and instance-credential addresses outside the link-local ranges (which are all refused).
_METADATA_ADDRESSES = frozenset(
    ipaddress.ip_address(a)
    for a in ("168.63.129.16", "100.100.100.200", "192.0.0.192", "fd00:ec2::254", "fd00:ec2::23", "fd20:ce::254")
)
_METADATA_NAMES = frozenset({"metadata.google.internal", "metadata"})
_NAT64 = ipaddress.ip_network("64:ff9b::/96")
_LOCAL_NAT64 = ipaddress.ip_network("64:ff9b:1::/48")  # RFC 8215

# KAN-690: how long browser_url_refusal waits for a name. Only that early check: the guard proxy hands a name
# that fails to resolve to the machine's own proxy, so a limit in checked_addresses or resolve would loosen it.
LOOKUP_LIMIT_S = 5.0


class AddressRefused(ValueError):
    """A host Operon's browser must not open. The message is written for the model and the person."""


def _embedded_ipv4(ip: ipaddress.IPv6Address) -> ipaddress.IPv4Address | None:
    """An IPv4 address hidden in an IPv6 one: mapped (::ffff:a.b.c.d), translated
    (::ffff:0:a.b.c.d), compatible (::a.b.c.d) or NAT64 (64:ff9b::a.b.c.d)."""
    if ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    if int(ip) >> 32 == 0xFFFF0000 or (int(ip) >> 32 == 0 and int(ip) > 1) or ip in _NAT64:
        return ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
    return None


def _carried_ipv4(ip: ipaddress.IPv6Address) -> list[ipaddress.IPv4Address]:
    """Every IPv4 address a 6to4, Teredo or local-use NAT64 address may lead to. Used only to refuse metadata:
    the network's NAT64 prefix length is not known here."""
    found = [ip.sixtofour] if ip.sixtofour is not None else []
    if ip.teredo is not None:
        found += ip.teredo  # the server and the client
    if ip in _LOCAL_NAT64:
        b = ip.packed
        # The last 32 bits, then RFC 6052's places for a /48, /56 and /64 prefix (byte 8 is skipped).
        found += [ipaddress.IPv4Address(v4) for v4 in (b[12:], b[6:8] + b[9:11], b[7:8] + b[9:12], b[9:13])]
    return found


def classify_address(ip: Address) -> str:
    """``METADATA``, ``PRIVATE`` (anything else that is not public) or ``PUBLIC``."""
    if isinstance(ip, ipaddress.IPv6Address):
        inner = _embedded_ipv4(ip)
        if inner is not None:
            return classify_address(inner)
        if any(classify_address(v4) == METADATA for v4 in _carried_ipv4(ip)):
            return METADATA
    if ip.is_link_local or ip in _METADATA_ADDRESSES:
        return METADATA
    if isinstance(ip, ipaddress.IPv6Address) and ip.is_site_local:
        return PRIVATE
    return PUBLIC if ip.is_global and not ip.is_multicast else PRIVATE


def is_metadata_name(host: str) -> bool:
    return host.rstrip(".").lower() in _METADATA_NAMES


def _literal(name: str) -> Address | None:
    """The address a host spells out (also bare decimal, hex and octal IPv4), or None for a name."""
    try:
        return ipaddress.ip_address(name.split("%")[0])
    except ValueError:
        value = ipv4_literal(name)
        return None if value is None else ipaddress.IPv4Address(value)


async def resolve(host: str, port: int) -> list[str]:
    """The addresses a host name resolves to (patched in tests). Raises OSError."""
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except UnicodeError as exc:  # a label too long to be a DNS name
        raise OSError(f"not a host name: {exc}") from exc
    return [str(info[4][0]).split("%")[0] for info in infos]


def _refused(host: str, kind: str, address: str | None) -> AddressRefused:
    shown = f"{host} ({address})" if address and address != host else host
    if kind == METADATA:
        return AddressRefused(f"{shown} is a cloud-metadata or link-local address; Operon's browser never opens one")
    return AddressRefused(
        f"{shown} is a local or private address; the person can allow these with {ALLOW_SETTING}=true"
    )


async def checked_addresses(host: str, port: int) -> list[str]:
    """The addresses the browser may connect to for ``host``. Raises ``AddressRefused``, or ``OSError``
    when the name does not resolve."""
    allow_private = get_settings().browser_allow_private
    host = host.strip("[]")
    name = host.rstrip(".").lower()
    if is_metadata_name(name):
        raise _refused(name, METADATA, None)
    literal = _literal(name)
    if literal is not None:
        addresses = [str(literal)]
    elif name == "localhost" or name.endswith(".localhost"):
        # Loopback by name (the browser never asks DNS for it), so no resolver or upstream proxy is asked.
        if not allow_private:
            raise _refused(name, PRIVATE, None)
        addresses = ["127.0.0.1", "::1"]
    else:
        addresses = await resolve(host, port)
    if not addresses:
        raise OSError(f"no address for {name}")
    for address in addresses:
        kind = classify_address(ipaddress.ip_address(address))
        if kind == METADATA or (kind == PRIVATE and not allow_private):
            raise _refused(name, kind, address)
    return addresses


async def browser_url_refusal(url: str, what: str = "navigate") -> str | None:
    """Why the browser must not open this web URL, or None. A name that does not resolve here (in time) is
    left to the browser's proxy, which checks every connection again."""
    web = parse_web_url(url)
    if web.network_host is None:
        return None
    try:
        async with asyncio.timeout(LOOKUP_LIMIT_S):  # its TimeoutError is an OSError
            await checked_addresses(web.network_host, 443 if web.scheme == "https" else 80)
    except AddressRefused as exc:
        return f"{what} blocked: {exc}"
    except OSError:
        return None
    return None
