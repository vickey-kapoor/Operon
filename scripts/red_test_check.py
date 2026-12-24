"""Red test check (KAN-280): a PR's new tests must fail on the base branch's code.

Every fix PR adds a test, but nothing proved the test would have caught the bug. This runs each changed
test module against the base commit's code. It passes if at least one changed test fails without the fix, and it
lists which modules were red and which passed on base. An import or collection error
alone is not proof: that module must pass at least one test on the PR's code. This
check cannot judge how strong a test's assertions are. Stdlib only, $0.

    python scripts/red_test_check.py --base SHA [--head REF] [--repo PATH] [--opt-out]

Code means a changed (or deleted) file under src/, scripts/, evals/ or .github/. Exit 0: at least one
changed test module fails on the base (good; an import-only failure counts only if that module passes
on the PR's code), or the check is skipped (no code change, nothing collected, no changed test with
changes only under scripts/, evals/ or .github/, or ``--opt-out`` for a PR labelled ``no-red-test``).

A PR that changes a Python file under src/ (src/**/*.py, deleted or moved out too: the diff runs with
--no-renames) but adds or edits no tests/**/test_*.py module fails (exit 1). A src change with no Python
file (prompt text, yaml, data) is skipped. A module whose tests are all skipped on the base counts as
"not run" (like nothing collected), not as passed. The import-error rule also applies to the changed
test module when ``tests/conftest.py`` fails to import something only the PR adds. A real test failure
(pytest exit 1) counts as red directly. So does a timeout at the full per-module limit (TIMEOUT_S, 5 minutes):
a hang the fix removes is proof too. A failure from a lazy import inside a test body counts as red directly too.

A timeout kills the test's whole process group (on Windows the whole process tree), so a process a test
started is killed with it, unless it left the group (its own session on Linux, or a parent that had already
exited on Windows); a short wait after the kill keeps such a process from hanging the check. All runs, on base
and on the PR's code, share one budget (TOTAL_BUDGET_S, 15 minutes; the CI job stops at 20, and setup takes a
few). Each module may use at most the time left. A module the budget cuts short, or never starts, is not red: it
is "out of time". If any module is red the check still passes and lists them. If none is red and any ran out of
time, the check fails (it cannot tell).

Otherwise, exit 1 if no module is red and the check is not skipped, or if a git command fails.
The reasons go to stderr and, when set, to ``$GITHUB_STEP_SUMMARY``.

CI runs main's copy of this file, so a change here takes effect for other PRs only after merge.
A new flag must be supported by main's copy before the workflow passes it (see the #374 lesson).
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from itertools import batched
from pathlib import Path, PurePosixPath
from typing import Any, Literal, NamedTuple, assert_never

TIMEOUT_S = 5 * 60
TOTAL_BUDGET_S = 15 * 60  # the CI job limit is 20 minutes and its setup takes a few, so every run shares 15
DRAIN_S = 5  # after a kill, wait this long for the output; a stray process holding the pipe must not hang the check
TAIL_LINES = 40
CODE_DIRS = ("src", "scripts", "evals", ".github")
PASSED_ROWS = 30  # passing tests listed by name per module; the rest are counted
FAILED_ROWS = 100  # failed, error and skipped tests listed by name per module, so a huge parametrised module keeps the summary small


def _markdown_item(reason: str) -> str:
    """One reason as a Markdown list item; the lines after the first go in a fenced block, so each
    test row or output line keeps its own line in the job summary."""
    head, _, rest = reason.partition("\n")
    rest = rest.strip("\n")
    if not rest:
        return f"- {head}"
    fence = "~" * max(4, 1 + max((len(run) for run in re.findall(r"~+", rest)), default=0))  # longer than any ~ run inside
    # Indented under the "- " so the block stays inside its list item (CommonMark).
    body = "\n".join(f"  {line}" if line else "" for line in rest.split("\n"))
    return f"- {head}\n\n  {fence}\n{body}\n  {fence}"


ReportVerdict = Literal["FAIL", "pass", "skipped"]


def _report(verdict: ReportVerdict, reasons: list[str], title: str = "Red test", *, cleanup_warnings: list[str] | None = None) -> None:
    if cleanup_warnings is not None:
        reasons = [*reasons, *cleanup_warnings]
    text = "\n".join(f"- {r}" for r in reasons)
    print(f"{title}: {verdict}\n{text}", file=sys.stderr)
    if cleanup_warnings is not None:
        cleanup_warnings.clear()
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        markdown = "\n".join(_markdown_item(r) for r in reasons)
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(f"### {title}: {verdict}\n\n{markdown}\n\n")


def _git(repo: Path, *args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True).stdout


def changed_files(repo: Path, base: str, head: str) -> tuple[list[str], set[str]]:
    """Read paths and deletions in one diff. With renames off, each status has exactly one path."""
    out = _git(repo, "diff", "--name-status", "-z", "--no-renames", "--diff-filter=ACMRD", f"{base}...{head}")
    fields = out.decode("utf-8", "replace").split("\0")[:-1]
    changes = list(batched(fields, 2, strict=True))
    return [path for _, path in changes], {path for status, path in changes if status == "D"}


def split_files(files: list[str]) -> tuple[list[str], list[str], list[str]]:
    """Return (changed files under tests/, changed tests/**/test_*.py files, code files)."""
    parts = [(f, PurePosixPath(f).parts) for f in files]
    tests = [f for f, p in parts if p[0] == "tests"]
    test_modules = [f for f, p in parts if p[0] == "tests" and fnmatch.fnmatchcase(p[-1], "test_*.py")]
    code = [f for f, p in parts if p[0] in CODE_DIRS]
    return tests, test_modules, code


def _tail(text: str) -> str:
    return "\n".join(text.splitlines()[-TAIL_LINES:])


def _outcomes(xml_path: Path) -> tuple[int, int] | None:
    """Return (passed, failed or errored) from a pytest junit file, or None if it is missing or unreadable."""
    try:
        root = ET.parse(xml_path).getroot()
    except (OSError, ET.ParseError):
        return None
    passed = failed = 0
    for suite in [root] if root.tag == "testsuite" else root.iter("testsuite"):
        n, f, e, sk = (int(suite.get(k, "0")) for k in ("tests", "failures", "errors", "skipped"))
        failed += f + e
        passed += max(n - f - e - sk, 0)
    return passed, failed


CaseStatus = Literal["failed", "error", "passed", "skipped"]


class Case(NamedTuple):
    name: str
    status: CaseStatus
    reason: str  # one line


REASON_CHARS = 200
NAME_CHARS = 300  # a long parametrised test id is trimmed too


def _cases(xml_path: Path) -> list[Case] | None:
    """Every test case of a pytest junit file with its result, or None if the file is missing or unreadable (KAN-317)."""
    try:
        root = ET.parse(xml_path).getroot()
    except (OSError, ET.ParseError):
        return None
    cases: list[Case] = []
    for tc in root.iter("testcase"):
        name = "::".join(p for p in (tc.get("classname", ""), tc.get("name", "")) if p)
        status: CaseStatus = "passed"
        reason = ""
        labels: tuple[tuple[str, CaseStatus], ...] = (("failure", "failed"), ("error", "error"), ("skipped", "skipped"))
        for tag, label in labels:
            el = tc.find(tag)
            if el is not None:
                status = label
                lines = (el.get("message") or "").strip().splitlines()
                reason = lines[0].strip()[:REASON_CHARS] if lines else ""
                break
        cases.append(Case(name, status, reason))
    return cases


def _format_cases(module: str, cases: list[Case] | None) -> str | None:
    """A report block listing each test of a module with its result on the base, or None without a junit file."""
    if cases is None:
        return None
    # Failures and errors first: they are what proves the fix; skipped next; passing tests last.
    # Passing tests prove nothing alone, so a few are named and the rest counted; failed ones are capped too.
    order: dict[CaseStatus, int] = {"failed": 0, "error": 0, "skipped": 1}
    other = sorted((case for case in cases if case.status != "passed"), key=lambda case: order.get(case.status, 1))
    passed = [case for case in cases if case.status == "passed"]

    def row(case: Case) -> str:
        name, status, reason = case
        return f"  {status}: {name[:NAME_CHARS]}" + (f" - {reason}" if reason else "")

    rows = [row(case) for case in other[:FAILED_ROWS]]
    if len(other) > FAILED_ROWS:
        rows.append(f"  ... and {len(other) - FAILED_ROWS} more failed, error or skipped")
    rows += [row(case) for case in passed[:PASSED_ROWS]]
    if len(passed) > PASSED_ROWS:
        rows.append(f"  ... and {len(passed) - PASSED_ROWS} more passed")
    return f"tests of {module} on base:\n" + ("\n".join(rows) if rows else "  (no test cases in the junit file)")


CONFTEST_IMPORT = re.compile(r"while loading conftest[\s\S]*?(ImportError|ModuleNotFoundError|AttributeError)")


Kind = Literal["red", "importonly", "importfailed", "notrun", "passed", "other", "outoftime"]
RunState = Literal["done", "timeout", "cut", "skipped"]
KINDS: tuple[Kind, ...] = ("red", "importonly", "importfailed", "notrun", "passed", "other", "outoftime")


def classify(code: int | None, output: str, counts: tuple[int, int] | None) -> Kind:
    """One of red, importonly, passed, notrun, other for a module's base run."""
    if code is None:
        return "red"  # timed out on base: a hang the fix removes is proof too
    if code == 1:
        return "red"
    if code == 2:
        return "importonly"
    if code == 5:
        return "notrun"
    if code == 4 and CONFTEST_IMPORT.search(output):
        return "importonly"
    if code == 0:
        if counts is not None and counts[0] == 0 and counts[1] == 0:
            return "notrun"
        return "passed"
    return "other"


def _remove_worktree(repo: Path, wt: Path, cleanup_warnings: list[str]) -> None:
    try:
        proc = subprocess.run(["git", "worktree", "remove", "--force", str(wt)], cwd=repo, capture_output=True)
        if proc.returncode == 0:
            return
    except OSError:
        pass
    # Prune can only remove the registration once the worktree directory is gone.
    shutil.rmtree(wt, ignore_errors=True)
    try:
        subprocess.run(["git", "worktree", "prune"], cwd=repo, capture_output=True)
    except OSError:
        pass  # cleanup is best effort; preserve the test verdict
    outcome = "it is still present" if wt.exists() else "fallback delete removed it"
    cleanup_warnings.append(f"warning: git could not remove worktree {wt}; {outcome}")


class Run(NamedTuple):
    """One pytest run. state: done (it exited), timeout (hit the full TIMEOUT_S, code None), cut (the total budget
    ended it early, code None) or skipped (no time was left, it never started, code None)."""

    code: int | None
    output: str
    counts: tuple[int, int] | None
    cases: list[Case] | None
    state: RunState

    @property
    def out_of_time(self) -> bool:
        """The total budget ended this run early or left no time to start it."""
        return self.state in ("cut", "skipped")


@dataclass
class Verdict:
    """One changed test module's base run and what it counts as."""

    module: str
    run: Run
    kind: Kind


class Budget:
    """The total time all pytest runs of one check share, counted from the first run."""

    def __init__(self) -> None:
        self.start: float | None = None

    def left(self) -> float:
        if self.start is None:
            self.start = time.monotonic()
        return TOTAL_BUDGET_S - (time.monotonic() - self.start)


def _text(data: str | bytes | None) -> str:
    return data if isinstance(data, str) else (data or b"").decode("utf-8", "replace")


def _kill_tree(proc: subprocess.Popen[str]) -> None:
    """Kill pytest and everything it started."""
    if sys.platform == "win32":
        try:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            pass
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    proc.kill()


def _run_pytest(cmd: list[str], cwd: Path, env: dict[str, str], budget: Budget, xml_path: Path) -> Run:
    """Run one pytest command in its own process group, inside the time left. On a timeout, or any other exit while waiting, the whole group is killed."""
    left = budget.left()
    if left <= 0:
        return Run(None, "", None, None, "skipped")
    limit = min(TIMEOUT_S, left)
    kwargs: dict[str, Any]
    if sys.platform == "win32":
        kwargs = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    else:
        kwargs = {"start_new_session": True}
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **kwargs)
    try:
        out, _ = proc.communicate(timeout=limit)
    except subprocess.TimeoutExpired as exc:
        _kill_tree(proc)
        partial = _text(exc.output)
        try:
            out, _ = proc.communicate(timeout=DRAIN_S)
        except subprocess.TimeoutExpired as late:
            out = _text(late.output) or partial
        return Run(None, out or partial, None, None, "timeout" if limit >= TIMEOUT_S else "cut")
    except BaseException:
        # In its own group pytest gets no Ctrl+C, so any other exit while waiting kills the tree too.
        _kill_tree(proc)
        raise
    return Run(proc.returncode, out, _outcomes(xml_path), _cases(xml_path), "done")


def run_on_head(repo: Path, head: str, modules: list[str], cleanup_warnings: list[str], budget: Budget) -> dict[str, Run]:
    """Run import-only modules in one worktree at the requested PR revision."""
    results: dict[str, Run] = {}
    with tempfile.TemporaryDirectory(prefix="red-test-head-", ignore_cleanup_errors=True) as tmp:
        wt = Path(tmp) / "wt"
        _git(repo, "worktree", "add", "--detach", str(wt), head)
        try:
            env = dict(os.environ)
            env["PYTHONPATH"] = os.pathsep.join(p for p in (str(wt / "src"), env.get("PYTHONPATH", "")) if p)
            for i, module in enumerate(modules):
                xml_path = Path(tmp) / f"junit-{i}.xml"
                cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={xml_path}", module]
                results[module] = _run_pytest(cmd, wt, env, budget, xml_path)
        finally:
            _remove_worktree(repo, wt, cleanup_warnings)
    return results


def run_on_base(repo: Path, base: str, head: str, tests: list[str], test_modules: list[str], cleanup_warnings: list[str], budget: Budget) -> list[tuple[str, Run]]:
    """Run each changed test module on the base code. Returns (module, its Run)."""
    results: list[tuple[str, Run]] = []
    with tempfile.TemporaryDirectory(prefix="red-test-", ignore_cleanup_errors=True) as tmp:
        wt = Path(tmp) / "wt"
        _git(repo, "worktree", "add", "--detach", str(wt), base)
        try:
            for rel in tests:
                dest = wt / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(_git(repo, "show", f"{head}:{rel}"))
            env = dict(os.environ)
            # The base code must win over an editable install that points at another checkout.
            env["PYTHONPATH"] = os.pathsep.join(p for p in (str(wt / "src"), env.get("PYTHONPATH", "")) if p)
            for i, module in enumerate(test_modules):
                xml_path = Path(tmp) / f"junit-{i}.xml"
                cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={xml_path}", module]
                results.append((module, _run_pytest(cmd, wt, env, budget, xml_path)))
        finally:
            _remove_worktree(repo, wt, cleanup_warnings)
    return results


def _describe(code: int) -> str:
    return f"pytest exited {code}"


def _head_passed(result: Run) -> bool:
    return result.code == 0 and result.counts is not None and result.counts[0] > 0


def _head_failure_reason(result: Run) -> str:
    if result.state == "skipped":
        return "the check's time budget ran out before it could run on the PR's code"
    if result.state == "cut":
        return "the check's time budget ran out while it ran on the PR's code"
    if result.state == "timeout":
        return "it timed out on the PR's code"
    if result.code == 5:
        return "on the PR's code it ran no test (pytest exit 5)"
    if result.counts is None:
        return "it gave no result on the PR's code"
    if result.code == 0 and result.counts[0] == 0:
        return "on the PR's code it ran no passing test"
    return "on the PR's code it failed"


def _resolve_kind(kind: Kind, head_result: Run) -> Kind:
    if kind != "importonly":
        return kind
    if _head_passed(head_result):
        return "red"
    return "importfailed"


def _report_git_failure(exc: subprocess.CalledProcessError, cleanup_warnings: list[str]) -> int:
    stderr = exc.stderr.decode("utf-8", "replace").strip()
    _report("FAIL", [f"{' '.join(exc.cmd)} failed (exit {exc.returncode}):\n{stderr}"], cleanup_warnings=cleanup_warnings)
    return 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check that a PR's changed tests fail on the base code.")
    ap.add_argument("--base", required=True, help="the base commit sha")
    ap.add_argument("--head", default="HEAD")
    ap.add_argument("--repo", default=".")
    ap.add_argument("--opt-out", action="store_true", help="the PR has label no-red-test")
    a = ap.parse_args(argv)

    if a.opt_out:
        _report("skipped", ["skipped: label no-red-test"])
        return 0
    repo = Path(a.repo).resolve()
    cleanup_warnings: list[str] = []
    try:
        files, deleted = changed_files(repo, a.base, a.head)
        tests, test_modules, code = split_files(files)
    except subprocess.CalledProcessError as exc:
        return _report_git_failure(exc, cleanup_warnings)
    # A deleted test file has nothing to copy to the base worktree and nothing to run: only code counts for it.
    tests = [f for f in tests if f not in deleted]
    test_modules = [f for f in test_modules if f not in deleted]
    src_py = any(PurePosixPath(f).parts[0] == "src" and f.endswith(".py") for f in code)
    if not test_modules and src_py:
        _report(
            "FAIL",
            [
                "This PR changes Python code under src/ but no test. Add a test that fails without the change, or, for a refactor "
                "that keeps behaviour the same, add label no-red-test, say why in the PR body, and re-run this check."
            ],
        )
        return 1
    if not test_modules:
        has_src = any(PurePosixPath(f).parts[0] == "src" for f in code)
        _report("skipped", ["src change has no Python code" if has_src else "no changed tests/**/test_*.py file"])
        return 0
    if not code:
        _report("skipped", ["no changed code file under src/, scripts/, evals/ or .github/"])
        return 0

    try:
        budget = Budget()
        try:
            results = run_on_base(repo, a.base, a.head, tests, test_modules, cleanup_warnings, budget)
            verdicts = [Verdict(m, r, "outoftime" if r.out_of_time else classify(r.code, r.output, r.counts)) for m, r in results]
            import_only = [v.module for v in verdicts if v.kind == "importonly"]
            head_results = run_on_head(repo, a.head, import_only, cleanup_warnings, budget) if import_only else {}
        except subprocess.CalledProcessError as exc:
            return _report_git_failure(exc, cleanup_warnings)
        missing_head_result = Run(1, "missing head result", None, None, "done")
        for v in verdicts:
            v.kind = _resolve_kind(v.kind, head_results.get(v.module, missing_head_result))
        case_blocks = [b for m, r in results if (b := _format_cases(m, r.cases))]
        red: list[Verdict] = []
        passed: list[str] = []
        notrun: list[str] = []
        cut: list[str] = []
        unstarted: list[str] = []
        importfailed: list[tuple[str, str]] = []
        other: list[tuple[str, int, str]] = []
        for v in verdicts:
            match v.kind:
                case "red":
                    red.append(v)
                case "passed":
                    passed.append(v.module)
                    if v.run.code is not None:
                        other.append((v.module, v.run.code, v.run.output))
                case "other":
                    if v.run.code is not None:
                        other.append((v.module, v.run.code, v.run.output))
                case "notrun":
                    notrun.append(v.module)
                case "importfailed":
                    importfailed.append((v.module, v.run.output))
                case "outoftime":
                    (cut if v.run.state == "cut" else unstarted).append(v.module)
                case "importonly":
                    raise AssertionError("importonly is resolved to red or importfailed before the report")
                case _:
                    assert_never(v.kind)
        budget_text = f"{TOTAL_BUDGET_S // 60}-minute" if TOTAL_BUDGET_S % 60 == 0 else f"{TOTAL_BUDGET_S:g}-second"
        lines = []
        if red:
            names = [f"{v.module} (timed out on base (counted as red))" if v.run.state == "timeout" else v.module for v in red]
            lines.append("red on base (fail without the fix): " + ", ".join(names))
        if passed:
            lines.append("passed on base (prove nothing alone): " + ", ".join(passed))
        if cut:
            lines.append(f"out of time (cut short by the check's {budget_text} budget; not counted as red): " + ", ".join(cut))
        if unstarted:
            lines.append(f"out of time (not run, the check's {budget_text} budget was used up; not counted as red): " + ", ".join(unstarted))
        for m, o in importfailed:
            head_result = head_results.get(m, missing_head_result)
            lines.append(f"{m} fails on base only because it cannot import, and {_head_failure_reason(head_result)}")
            lines.append(f"base pytest output of {m} (tail):\n{_tail(o)}")
            lines.append(f"head pytest output of {m} (tail):\n{_tail(head_result.output)}")
        if notrun:
            lines.append("not run on base (nothing collected, or every test skipped): " + ", ".join(notrun))
        errors = [f"{m}: {_describe(c)}" for m, c, _ in other if c != 0]
        detail = [f"base pytest output of {m} (tail):\n{_tail(o)}" for m, _, o in other]
        head_out_of_time = [m for m, _ in importfailed if head_results.get(m, missing_head_result).out_of_time]
        if not red and (cut or unstarted or head_out_of_time):
            _report(
                "FAIL",
                [
                    f"the check's {budget_text} budget ran out before it could show a changed test fails without the fix",
                    *lines,
                    *errors,
                    "split the slow tests so the check can finish, or add label `no-red-test`, say why in the PR body, and re-run this job",
                    *case_blocks,
                    *detail,
                ],
                cleanup_warnings=cleanup_warnings,
            )
            return 1
        if not red and not other and not importfailed:
            _report("skipped", ["no changed test module ran on the base (nothing collected, or every test skipped)", *lines, *case_blocks], cleanup_warnings=cleanup_warnings)
            return 0
        if red:
            _report("pass", ["at least one changed test fails without the fix, good", *lines, *case_blocks, f"base pytest output of {red[0].module} (tail):\n{_tail(red[0].run.output)}"], cleanup_warnings=cleanup_warnings)
            return 0
        _report(
            "FAIL",
            [
                "no changed test fails without the fix, so they don't prove it",
                *lines,
                *errors,
                *case_blocks,
                "make a test that fails without the fix; for a refactor that keeps behaviour the same, or when the "
                "changed tests pass on base by design (e.g. a new guard in tests/test_invariants.py), add label "
                "`no-red-test`, say why in the PR body, and re-run this job",
                *detail,
            ],
            cleanup_warnings=cleanup_warnings,
        )
        return 1
    finally:
        for warning in cleanup_warnings:
            print(warning, file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
