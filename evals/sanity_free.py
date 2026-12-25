"""The sanity test with scripted answers (KAN-526, $0): the real desktop, the real ``operon run``, the real checks.

    python -m evals.sanity_free --osworld-repo ~/OSWorld --operon-python <operon venv>/bin/python --out DIR

The model is a local fake of the Gemini endpoint. Each of the five tasks of ``evals.sanity`` is run twice through
``evals.sanity`` itself: a right script must pass, and a wrong one must fail and be put down to the model. It runs in
OSWorld's Python (no ``operon`` import), only with ``GEMINI_API_KEY`` unset or ``fake-test-key`` and no other model
key. On a case not as expected it prints the reason, the end of the task log and a small picture of the screen.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest import mock

from evals import sanity
from evals.gemini_stub import Stub, call, wait
from evals.osworld import make_env

FAKE_KEY = "fake-test-key"
WORD = "pumpkin"  # the word the scroll page ends with in this check
WRONG_WORD = "walrus"
LOG_LINES = 40


class NotAsExpected(Exception):
    """A case did not end the way it must."""


def text(words: str) -> dict[str, Any]:
    return {"text": words}


def _save() -> list[dict[str, Any]]:
    return [call("key_combination", keys="ctrl+s"), wait(), text("Done.")]


def _typing(word: str) -> list[dict[str, Any]]:
    return [wait(), call("type", text=word, press_enter=False), *_save()]


def _button(x: int) -> list[dict[str, Any]]:
    return [wait(), call("click_at", x=x, y=500), wait(), text("Done.")]


def _cell(number: str) -> list[dict[str, Any]]:
    # Calc opens on A1: one down and one right is B2.
    return [wait(), call("press_key", key="down"), call("press_key", key="right"),
            call("type", text=number, press_enter=True), *_save()]


def _scroll(answer: str) -> list[dict[str, Any]]:
    return [wait(), call("press_key", key="end"), wait(), text(answer)]


def _rename(name: str) -> list[dict[str, Any]]:
    # F2 selects the name without its ending, so everything is selected before typing the whole new name.
    return [wait(), call("press_key", key="f2"), wait(), call("key_combination", keys="ctrl+a"),
            call("type", text=name, press_enter=True), wait(), text("Done.")]


@dataclass(frozen=True)
class Case:
    task_id: str
    right: bool
    script: list[dict[str, Any]]

    @property
    def side(self) -> str:
        return "right" if self.right else "wrong"

    @property
    def name(self) -> str:
        return f"{self.task_id} {self.side}"


CASES = (
    Case("typing", True, _typing("hello")), Case("typing", False, _typing("hullo")),
    Case("button", True, _button(500)), Case("button", False, _button(80)),  # 80: blank page beside the button
    Case("cell", True, _cell("42")), Case("cell", False, _cell("41")),
    Case("scroll", True, _scroll(WORD)), Case("scroll", False, _scroll(WRONG_WORD)),
    Case("rename", True, _rename("new-name.txt")), Case("rename", False, _rename("wrong-name.txt")),
)


class SharedEnv:
    """One ``DesktopEnv`` for every case (its reset restores the desktop); only ``finish`` closes it."""

    def __init__(self, factory: Callable[[Path], Any]) -> None:
        self.factory = factory
        self.env: Any = None

    def __call__(self, repo: Path) -> SharedEnv:
        if self.env is None:
            self.env = self.factory(repo)
        return self

    def reset(self, task_config: dict[str, Any]) -> Any:
        return self.env.reset(task_config=task_config)

    @property
    def vm_ip(self) -> str:
        return self.env.vm_ip

    @property
    def server_port(self) -> int:
        return self.env.server_port

    def close(self) -> None:
        pass  # evals.sanity closes its env after each run

    def finish(self) -> None:
        close = getattr(self.env, "close", None)
        if close:
            close()


def check_case(case: Case, row: dict[str, Any]) -> None:
    """Raise NotAsExpected unless the result row is what the case must give."""
    seen = f"status {row.get('status')}, {row.get('note')}, {row.get('error') or row.get('failure_cause')}"
    if case.right:
        if row.get("status") != "passed":
            raise NotAsExpected(f"a right answer did not pass: {seen}")
    elif row.get("status") != "failed" or sanity.classify(row) != "model":
        raise NotAsExpected(f"a wrong answer did not fail as the model's: {seen}")


def run_case(case: Case, args: argparse.Namespace, out: Path, env: SharedEnv) -> None:
    """One case through ``evals.sanity``'s own ``main()`` with the scripted model."""
    folder = out / case.side
    before = set(folder.rglob("sanity-*.json"))
    stub = Stub(case.script)
    try:
        code = sanity.main(["run", "--only", case.task_id, "--out", str(folder), "--total-cost-usd", "5",
                            "--osworld-repo", args.osworld_repo, "--operon-python", args.operon_python,
                            "--gemini-base-url", stub.url], env_factory=env, choose_word=lambda words: WORD)
    finally:
        stub.stop()
    if code != 0:
        raise NotAsExpected(f"evals.sanity exited {code}")
    new = sorted(set(folder.rglob("sanity-*.json")) - before)
    if not new:
        raise NotAsExpected("no report was written")
    rows = json.loads(new[-1].read_text(encoding="utf-8"))["results"]
    if not rows:
        raise NotAsExpected("the report has no result")
    print(json.dumps(rows[0], indent=1), flush=True)
    check_case(case, rows[0])


def screen_jpeg(env: SharedEnv) -> str:
    """The VM's screen now, at most 960 wide, as base64 JPEG."""
    import httpx
    from PIL import Image

    response = httpx.get(f"http://{env.vm_ip}:{env.server_port}/screenshot", timeout=30, trust_env=False)
    response.raise_for_status()
    with Image.open(io.BytesIO(response.content)) as image:
        picture = image.convert("RGB")
        picture.thumbnail((960, 960))
        out = io.BytesIO()
        picture.save(out, "JPEG", quality=50)
    return base64.b64encode(out.getvalue()).decode()


def show(case: Case, out: Path, env: SharedEnv, *, shot: Callable[[SharedEnv], str] = screen_jpeg) -> None:
    """What the job log must hold to debug a case: it cannot be read from the artifacts."""
    log = out / case.side / "gemini" / "sanity-logs" / f"{case.task_id}.log"
    try:
        print(f"--- last {LOG_LINES} lines of {log.name} ---")
        print("\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-LOG_LINES:]))
    except OSError:
        print("(no task log)")
    try:
        picture = shot(env)
    except Exception as exc:  # the picture is a help only
        print(f"(no screen picture: {type(exc).__name__}: {exc})")
        return
    print(f"----- BEGIN SCREEN JPEG BASE64 {case.name} -----")
    print(picture)
    print(f"----- END SCREEN JPEG BASE64 {case.name} -----", flush=True)


def main(argv: list[str] | None = None, *, runner: Callable[..., None] = run_case,
         env_factory: Callable[[Path], Any] = make_env, clock: Callable[[], float] = time.monotonic) -> int:
    """``runner`` and ``env_factory`` are replaced in tests."""
    parser = argparse.ArgumentParser(prog="evals.sanity_free", description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--osworld-repo", default=os.environ.get("OSWORLD_REPO", ""), help="path to an OSWorld checkout")
    parser.add_argument("--operon-python", default=sys.executable, help="Python that has Operon installed (3.14)")
    parser.add_argument("--out", default=".var/sanity-free", help="reports, run folders and logs")
    parser.add_argument("--only", default="", help="run only this task's two cases")
    parser.add_argument("--budget-minutes", type=float, default=0.0, help="stop starting cases after this long (0 = no limit)")
    args = parser.parse_args(argv)
    if os.environ.get("GEMINI_API_KEY", FAKE_KEY) != FAKE_KEY or any(
            os.environ.get(name) for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY")):
        print(f"refusing to start: GEMINI_API_KEY must be unset or {FAKE_KEY}, with no other model key "
              "(this check calls no real model)")
        return 2
    cases = [c for c in CASES if not args.only or c.task_id == args.only]
    if not cases:
        parser.error(f"--only must be one of: {', '.join(t['id'] for t in sanity.TASKS)}")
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
                    print(f"NOT AS EXPECTED: {case.name}: {type(exc).__name__}: {exc}", flush=True)
                    show(case, out, env)
                else:
                    print(f"OK: {case.name}", flush=True)
        finally:
            env.finish()
    print(f"{len(cases) - failed} of {len(cases)} cases as expected")
    return 1 if failed else 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
