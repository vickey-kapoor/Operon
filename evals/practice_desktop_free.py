"""The desktop practice tasks with scripted answers (KAN-577, $0): the real desktop, ``operon run`` and graders.

    python -m evals.practice_desktop_free --part osworld-verified --osworld-repo ~/OSWorld \\
        --operon-python <operon venv>/bin/python --out DIR

The model is a local fake of the Gemini endpoint. Each task of ``evals.practice_desktop`` is run twice through that
module itself: a right script must pass, and a wrong one must fail and be put down to the model. It runs in OSWorld's
Python (no ``operon`` import), only with ``GEMINI_API_KEY`` unset or ``fake-test-key`` and no other model key. On a
case not as expected it prints the reason, the end of the task log and a small picture of the screen.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest import mock

from evals import practice_desktop as practice
from evals.bench_runner import error_text
from evals.gemini_stub import Stub, call, wait
from evals.osworld import make_env
from evals.sanity_free import (
    FAKE_KEY,
    LOG_LINES,
    NotAsExpected,
    SharedEnv,
    check_case,
    screen_jpeg,
    text,
)

# Scripts use the keyboard only: no screen position to get wrong.
Script = list[dict[str, Any]]


def key(name: str, times: int = 1) -> Script:
    return [call("press_key", key=name)] * times


def chord(keys: str) -> Script:
    return [call("key_combination", keys=keys)]


def typed(words: str, *, enter: bool = False) -> Script:
    return [call("type", text=words, press_enter=enter)]


def lines(*words: str) -> Script:
    """Each text followed by Enter."""
    return [step for word in words for step in typed(word, enter=True)]


def done() -> Script:
    return [wait(), text("Done.")]


def terminal(command: str) -> Script:
    return [call("launch_app", app="terminal"), wait(), *typed(command, enter=True)]


def _script(task_id: str, right: bool) -> Script:
    """The steps after the first wait."""
    # LibreOffice may open its "Tip of the Day" box over the document; Escape closes it and changes nothing else.
    office = any(command[0] == "soffice" for command in practice.APPS[task_id][0])
    return [*(key("escape") if office else []), *_keys(task_id, right)]


def _keys(task_id: str, right: bool) -> Script:
    d = practice.VM_DIR
    if task_id == "chrome-code":
        return lines("QX-4817" if right else "QX-4871")
    if task_id == "writer-line":
        last = practice.WRITER_LAST if right else "Approved by Dana Ray"
        return [*chord("ctrl+end"), *key("enter"), *typed(last), *chord("ctrl+s")]
    if task_id == "calc-total":
        return [*chord("ctrl+home"), *key("right"), *key("down", 4), *lines("=SUM(B2:B4)" if right else "=SUM(B2:B3)"),
                *chord("ctrl+s")]
    if task_id == "impress-title":
        title = practice.NEW_TITLE if right else "Launch Plan 2026"
        # Tab picks the slide's first object (the title), F2 edits its text.
        return [*key("tab"), *key("f2"), *chord("ctrl+a"), *typed(title), *key("escape", 2), *chord("ctrl+s")]
    if task_id == "gimp-gray":
        # "/" is GIMP's "search and run a command".
        convert = [*key("/"), wait(), *typed("grayscale"), wait(), *key("enter"), wait()] if right else []
        return [*convert, *chord("ctrl+shift+e"), wait(), *chord("ctrl+a"), *typed("gray.png", enter=True), wait(),
                *key("enter")]
    if task_id == "vlc-playlist":
        name = "mix.xspf" if right else "mixed.xspf"
        return [*chord("ctrl+y"), wait(), *chord("ctrl+a"), *typed(f"{d}/{name}", enter=True)]
    if task_id == "vscode-value":
        return [*chord("ctrl+g"), *typed("3", enter=True), *key("end"), *key("backspace", 2),
                *typed("45" if right else "54"), *chord("ctrl+s")]
    if task_id == "setting-dnd":
        return terminal(f"gsettings set {' '.join(practice.DND)} {'false' if right else 'true'}")
    if task_id == "two-apps-count":
        return [*chord("ctrl+home"), *key("right"), *key("down"), *lines("37" if right else "4"), *chord("ctrl+s")]
    if task_id == "order-totals":
        total = sum(practice.LINE_TOTALS)
        return [*chord("ctrl+home"), *key("right", 2), *key("down"),
                *lines(*map(str, practice.LINE_TOTALS), str(total)), *chord("ctrl+s"), wait(),
                *terminal(f"echo {total if right else total - 1} > {d}/total.txt")]
    if task_id == "event-reply":
        # Lines 3 and 4 of the letter. Closing Writer leaves Chrome, with the form's box in focus.
        return [*chord("ctrl+home"), *key("down", 2), *key("end"), *typed(" Juniper Hall"), *key("down"), *key("end"),
                *typed(" 14 March 2027" if right else " 14 May 2027"), *chord("ctrl+s"), wait(), *chord("ctrl+q"),
                wait(), *lines(practice.BOOKING)]
    if task_id == "unpaid-invoices":
        names = practice.UNPAID if right else (*practice.UNPAID, "invoice-103.txt")
        move = " ".join(f"{d}/inbox/{name}" for name in names)
        return [*chord("ctrl+home"), *key("right"), *key("down"), *lines("500"), *chord("ctrl+s"), wait(),
                *terminal(f"mkdir -p {d}/unpaid && mv {move} {d}/unpaid/")]
    raise ValueError(f"unknown task {task_id}")


@dataclass(frozen=True)
class Case:
    task_id: str
    part: str
    right: bool

    @property
    def side(self) -> str:
        return "right" if self.right else "wrong"

    @property
    def name(self) -> str:
        return f"{self.task_id} {self.side}"

    @property
    def script(self) -> Script:
        return [wait(), *_script(self.task_id, self.right), *done()]


CASES = tuple(Case(t["id"], t["part"], right) for t in practice.TASKS for right in (True, False))


def _folder(case: Case, out: Path) -> Path:
    return out / case.side / case.task_id  # a folder each: report names only differ by the second


def run_case(case: Case, args: argparse.Namespace, out: Path, env: SharedEnv) -> None:
    """One case through ``evals.practice_desktop``'s own ``main()`` with the scripted model."""
    folder = _folder(case, out)
    before = set(folder.glob("practice-*.json"))
    stub = Stub(case.script)
    try:
        code = practice.main(["run", "--part", case.part, "--only", case.task_id, "--out", str(folder),
                              "--max-cost-usd", "5", "--osworld-repo", args.osworld_repo,
                              "--operon-python", args.operon_python, "--gemini-base-url", stub.url], env_factory=env)
    finally:
        stub.stop()
    if code != 0:
        raise NotAsExpected(f"evals.practice_desktop exited {code}")
    new = sorted(set(folder.glob("practice-*.json")) - before)
    if not new:
        raise NotAsExpected("no report was written")
    rows = json.loads(new[-1].read_text(encoding="utf-8"))["results"]
    if not rows:
        raise NotAsExpected("the report has no result")
    print(json.dumps(rows[0], indent=1), flush=True)
    check_case(case, rows[0])


def show(case: Case, out: Path, env: SharedEnv, *, shot: Callable[[SharedEnv], str] = screen_jpeg) -> None:
    """What the job log must hold to debug a case: it cannot be read from the artifacts."""
    log = _folder(case, out) / "practice-logs" / f"{case.task_id}.log"
    try:
        print(f"--- last {LOG_LINES} lines of {log.name} ---")
        print("\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-LOG_LINES:]))
    except OSError:
        print("(no task log)")
    try:
        picture = shot(env)
    except Exception as exc:  # the picture is a help only
        print(f"(no screen picture: {error_text(exc, sys.maxsize)})")
        return
    print(f"----- BEGIN SCREEN JPEG BASE64 {case.name} -----")
    print(picture)
    print(f"----- END SCREEN JPEG BASE64 {case.name} -----", flush=True)


def main(argv: list[str] | None = None, *, runner: Callable[..., None] = run_case,
         env_factory: Callable[[Path], Any] = make_env, clock: Callable[[], float] = time.monotonic) -> int:
    """``runner`` and ``env_factory`` are replaced in tests."""
    parser = argparse.ArgumentParser(prog="evals.practice_desktop_free", description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--osworld-repo", default=os.environ.get("OSWORLD_REPO", ""), help="path to an OSWorld checkout")
    parser.add_argument("--operon-python", default=sys.executable, help="Python that has Operon installed (3.14)")
    parser.add_argument("--out", default=".var/practice-desktop-free", help="reports, run folders and logs")
    parser.add_argument("--part", default="", choices=("", *practice.PARTS), help="run only this part's cases")
    parser.add_argument("--only", default="", help="run only this task's two cases")
    parser.add_argument("--budget-minutes", type=float, default=0.0, help="stop starting cases after this long (0 = no limit)")
    args = parser.parse_args(argv)
    if os.environ.get("GEMINI_API_KEY", FAKE_KEY) != FAKE_KEY or any(
            os.environ.get(name) for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY")):
        print(f"refusing to start: GEMINI_API_KEY must be unset or {FAKE_KEY}, with no other model key "
              "(this check calls no real model)")
        return 2
    cases = [c for c in CASES if (not args.part or c.part == args.part) and (not args.only or c.task_id == args.only)]
    if not cases:
        parser.error(f"--only must be one of the tasks of the part: {', '.join(t['id'] for t in practice.TASKS)}")
    out = Path(args.out).resolve()
    env = SharedEnv(env_factory)
    started, failed = clock(), 0
    # Set for the task runs, so no key or cloud routing from a .env file or the shell is used.
    with mock.patch.dict(os.environ, {"GEMINI_API_KEY": FAKE_KEY, "OPERON_USE_VERTEX": "false"}):
        try:
            for case in cases:
                if args.budget_minutes and clock() - started >= args.budget_minutes * 60:
                    failed += 1
                    print(f"NOT RUN: {case.name}: the time budget is used up", flush=True)
                    continue
                try:
                    runner(case, args, out, env)
                except (Exception, SystemExit) as exc:  # one case's failure must not hide the others
                    failed += 1
                    print(f"NOT AS EXPECTED: {case.name}: {error_text(exc, sys.maxsize)}", flush=True)
                    show(case, out, env)
                else:
                    print(f"OK: {case.name}", flush=True)
        finally:
            env.finish()
    print(f"{len(cases) - failed} of {len(cases)} cases as expected")
    return 1 if failed else 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
