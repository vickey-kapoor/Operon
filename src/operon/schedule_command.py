"""``operon schedule``: run a task later, or every week (KAN-556).

It talks to the running API (``operon serve`` or ``operon app``), which starts each task when it is due.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from typing import Any
from urllib.parse import quote

from operon.core.settings import get_settings

_RUNS_WHILE = "It only runs while Operon is running (`operon serve` or `operon app`) on this computer."


def _line(entry: dict[str, Any]) -> str:
    when = entry["next_at"].replace("T", " ") if entry["next_at"] else "done"
    every = "weekly" if entry["repeat"] == "weekly" else "once"
    last = entry["last_status"] or "-"
    if entry["last_run_id"]:
        last += f" (run {entry['last_run_id']})"
    if entry["last_error"]:
        last += f": {entry['last_error']}"
    tools = ""
    if "tools_on" in entry:  # KAN-639: the task has its own tools
        on, changed = entry["tools_on"], entry["tools_changed"]
        tools = f"  {on} {'tool' if on == 1 else 'tools'} on" + (f", {changed} changed" if changed else "")
    return f"{entry['id']}  {when:<16}  {every:<6}  {entry['intent'][:60]}{tools}  last: {last}"


async def _call(args: argparse.Namespace) -> int:
    from operon import cli
    from operon.api.auth import client_api_key

    base = args.api or get_settings().api_url or cli._DEFAULT_API
    try:
        key = cli._resolve_api_key(args)
    except ValueError as exc:
        print(f"operon schedule: {exc}", file=sys.stderr)
        return 2
    if not cli._api_answers(base):
        print(f"operon schedule: no API answers at {base}. Start it with `operon serve` first.", file=sys.stderr)
        return 1
    client = cli.RemoteClient(base, key or client_api_key())
    try:
        if args.action == "add":
            body: dict[str, Any] = {
                "intent": args.task, "at": args.at, "repeat": "weekly" if args.weekly else "once",
                "environment": "desktop" if args.desktop else "browser", "max_steps": args.max_steps,
            }
            for name, value in (("start_url", args.url), ("permission_mode", args.mode),
                                ("max_cost_usd", args.max_usd)):
                if value is not None:
                    body[name] = value
            entry = await client.add_schedule(body)
            every = " and every week after that" if entry["repeat"] == "weekly" else ""
            print(f"Scheduled {entry['id']}: {entry['next_at'].replace('T', ' ')}{every}.")
            print(_RUNS_WHILE)
        elif args.action == "list":
            entries = (await client.schedules())["schedules"]
            if not entries:
                print("No scheduled tasks.")
            for entry in entries:
                print(_line(entry))
            if entries:
                print(_RUNS_WHILE)
        else:
            await client.remove_schedule(quote(args.id, safe=""))
            print(f"Removed {args.id}.")
    except cli.NoGoodAnswer:
        print("operon schedule: Operon gave no good answer; check `operon schedule list` before you try again.",
              file=sys.stderr)
        return 1
    except Exception as exc:  # a refusal or an unreachable API ends the command
        print(f"operon schedule: {exc}", file=sys.stderr)
        return 1
    finally:
        await client.close()
    return 0


def add_parser(sub: Any) -> None:
    parser = sub.add_parser("schedule", help="run a task later or every week (needs a running `operon serve`)")
    actions = parser.add_subparsers(dest="action", required=True)
    add = actions.add_parser("add", help="schedule a task")
    add.add_argument("task", help="what Operon should do, in plain words")
    add.add_argument("--at", required=True, help='local date and time, for example "2027-01-04 08:00"')
    add.add_argument("--weekly", action="store_true", help="again every week on the same day and time")
    add.add_argument("--desktop", action="store_true", help="run on the desktop instead of in the browser")
    add.add_argument("--url", default=None, help="page to open first (browser)")
    add.add_argument("--mode", choices=["ask", "risky", "auto"], default=None, help="permission mode")
    add.add_argument("--max-steps", type=int, default=25, help="step limit (default 25)")
    add.add_argument("--max-usd", type=float, default=None, help="dollar limit (default OPERON_MAX_TASK_USD)")
    listing = actions.add_parser("list", help="list the scheduled tasks")
    remove = actions.add_parser("remove", help="remove a scheduled task")
    remove.add_argument("id", help="its id (see `operon schedule list`)")
    for command in (add, listing, remove):
        command.add_argument("--api", default=None, help="API address (default $OPERON_API_URL or localhost:8080)")
        command.add_argument("--api-key", default=None, help="API key (default: API_KEYS, else .var/api-key)")
        command.add_argument("--api-key-file", default=None, help="file holding the API key")
        command.set_defaults(func=lambda a: asyncio.run(_call(a)))
