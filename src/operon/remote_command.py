"""``operon remote``: pair a phone, list paired phones, remove them (KAN-557, docs/remote.md)."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime

from operon.core.settings import get_settings


def _when(stamp: float | None) -> str:
    return datetime.fromtimestamp(stamp).strftime("%Y-%m-%d %H:%M") if stamp is not None else "never"


def _pair(args: argparse.Namespace) -> int:
    from operon.api.remote import pairing
    from operon.api.remote.server import blocked_reason

    settings = get_settings()
    if not settings.remote:
        print("Remote tasks are off. Set OPERON_REMOTE=on first (docs/remote.md).", file=sys.stderr)
        return 1
    try:
        code = pairing.create_code(args.name)
    except pairing.PairingError as exc:
        print(f"operon remote pair: {exc}", file=sys.stderr)
        return 1
    reason = blocked_reason(settings)
    if reason is not None:
        print(f"Warning: the server will not open the phone's port: {reason}.", file=sys.stderr)
    print(f"Pairing code for {code.name!r}: {code.code}")
    print("Type it on the phone's Operon page. It works once, for 10 minutes.")
    return 0


def _list(_args: argparse.Namespace) -> int:
    from operon.api.remote import pairing

    try:
        devices = pairing.list_devices()
    except pairing.PairingError as exc:
        print(f"operon remote list: {exc}", file=sys.stderr)
        return 1
    if not devices:
        print("No paired devices.")
    for d in devices:
        print(f"{d['name']}: paired {_when(d['created'])}, expires {_when(d['expires'])}, "
              f"last used {_when(d['last_used'])}")
    return 0


def _remove(args: argparse.Namespace) -> int:
    from operon.api.remote import pairing

    if bool(args.name) == args.all:
        print("Give one device name, or --all.", file=sys.stderr)
        return 2
    try:
        removed = pairing.remove(None if args.all else args.name)
    except pairing.PairingError as exc:
        print(f"operon remote remove: {exc}", file=sys.stderr)
        return 1
    if args.all:
        print(f"Removed every paired device ({len(removed)}) and any waiting code.")
    elif removed:
        print(f"Removed {args.name!r}.")
    else:
        print("No paired device has that name (see `operon remote list`).", file=sys.stderr)
        return 1
    return 0


def add_parser(sub) -> None:
    parser = sub.add_parser("remote", help="pair a phone to start tasks from it (off by default; docs/remote.md)")
    actions = parser.add_subparsers(dest="remote_command", required=True)
    pair = actions.add_parser("pair", help="show a one-time code to type on the phone")
    pair.add_argument("--name", default=None, help="a name for the device (default: phone, phone-2, ...)")
    pair.set_defaults(func=_pair)
    actions.add_parser("list", help="paired devices and when each was last used").set_defaults(func=_list)
    remove = actions.add_parser("remove", help="cut a device off")
    remove.add_argument("name", nargs="?", default=None)
    remove.add_argument("--all", action="store_true", help="cut every device off")
    remove.set_defaults(func=_remove)
