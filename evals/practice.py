"""The practice set (KAN-577): our own tasks shaped like the five benchmarks, run before a benchmark run.

    python -m evals.practice list [--part NAME]   # free

For each benchmark it shows the practice tasks, the free check and the command to run before that benchmark.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from dataclasses import dataclass

from evals.practice_screens import TARGETS
from evals.practice_tasks import MIND2WEB_TASKS, WEBARENA_TASKS

PARTS = ("osworld-verified", "osworld-2", "online-mind2web", "webarena-verified", "screenspot-pro")
_SERVER = ("needs a server started with OPERON_BROWSER_PROFILE=off: "
           "python -m uvicorn operon.api.server:app --host 127.0.0.1 --port 8080")


@dataclass(frozen=True)
class Part:
    name: str
    tasks: tuple[tuple[str, str], ...]  # (id, instruction)
    free: str  # a command that spends nothing
    paid: str  # the command to run before the benchmark; it calls a real model and spends money
    note: str = ""


def _live(suite: str) -> tuple[str, str]:
    return (f"python -m evals.live_bench --suite {suite} --list",
            f"python -m evals.live_bench --suite {suite} --max-cost-usd 1")


def _desktop(part: str) -> Part:
    try:
        tasks = importlib.import_module("evals.practice_desktop").TASKS
    except ModuleNotFoundError as exc:
        if exc.name != "evals.practice_desktop":
            raise
        tasks = []  # until the desktop half of KAN-577 is merged
    return Part(part, tuple((t["id"], t["instruction"]) for t in tasks if t["part"] == part),
                "python -m evals.practice_desktop_free", f"python -m evals.practice_desktop run --part {part}")


def parts() -> list[Part]:
    mind2web = Part("online-mind2web", tuple((t.name, t.intent) for t in MIND2WEB_TASKS), *_live("practice-mind2web"),
                    note=_SERVER)
    webarena = Part("webarena-verified", tuple((t.name, f"[{t.kind}] {t.intent}") for t in WEBARENA_TASKS),
                    *_live("practice-webarena"), note=_SERVER)
    screens = Part("screenspot-pro", tuple((t.id, t.instruction) for t in TARGETS),
                   "python -m evals.practice_screens generate", "python -m evals.practice_screens run --max-cost-usd 1")
    return [_desktop("osworld-verified"), _desktop("osworld-2"), mind2web, webarena, screens]


def format_part(part: Part) -> str:
    lines = [f"== {part.name} ({len(part.tasks)} tasks)"]
    lines += [f"  {task_id:30} {instruction}" for task_id, instruction in part.tasks]
    lines.append(f"  free (no model call): {part.free}")
    lines.append(f"  before the benchmark (SPENDS MONEY, needs Vickey's OK): {part.paid}")
    if part.note:
        lines.append(f"  {part.note}")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="evals.practice", description=(__doc__ or "").split("\n")[0])
    parser.add_argument("command", choices=("list",))
    parser.add_argument("--part", action="append", choices=PARTS, help="only these benchmarks' parts")
    args = parser.parse_args(argv)
    print("\n\n".join(format_part(p) for p in parts() if not args.part or p.name in args.part))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
