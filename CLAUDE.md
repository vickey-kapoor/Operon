# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Operon is a vision-first computer-use agent: it drives browsers and desktop apps from pixels by default, and is becoming
a hybrid one (code, screen structure, pixels; the model picks, see the first invariant).

This file loads into every session and nearly every subagent, so keep it short (under 20,000 bytes, a test checks) and never `@`-import a file
here. Detail lives in the files below. Open one only when your task needs it, and search it (`grep -n`) before reading
it whole.

| When | Read |
|---|---|
| Building a story, or any code change | `docs/local-playbook.md` and the `pipeline` skill |
| Opening, reviewing or merging a PR | `docs/merging.md` (the full merge rule) |
| Jira, Confluence, planning, paid runs, infrastructure, talking to Vickey | `docs/CLAUDE-CODE-REFERENCE.md` (master copy of Vickey's standing rules) |
| A command that is not below | `docs/commands.md` |
| Benchmarks, the eval dashboard | `docs/benchmarks-reference.md` |
| Long-form design; contributor conventions | `docs/architecture.md`; `AGENTS.md` |

## Rules that always apply

- **No paid run without Vickey's explicit OK for that run and its cost**: no `/bench` comment, no manual start of a paid
  workflow, no local run with a real model key, no PR whose own CI uses one. Never approve a waiting `paid-runs` run, never
  change that environment, never add a model key as a repo secret. A "merge", a green check or an OK to something else is
  not an OK. Every test command uses `GEMINI_API_KEY=fake-test-key`.
- While an open issue labelled `auto-work-paused` exists, nothing is merged, by the gate or by hand.
- The gate merges `low-risk` and `risky` PRs. Never enable GitHub's auto-merge, and never merge by hand except as
  `docs/merging.md` allows. Every PR needs a "Real check:" line (a $0 run of the head commit) and a "Who did what" line.
- Never skip, disable or weaken a test or check, and never add an ignore to get green. Fix the cause.
- Work only on Jira stories Vickey approved (her "Approved", or label `spec-approved` or `tech-debt`; her yes on an
  epic or spec covers all its stories, so never ask for each). Never type "Approved" for her. Start every Jira comment with "(from Claude)".
- Every claim to Vickey names its source (link, command output, `file:line`, test run) or says "not checked" (KAN-334).
  Write to her in plain, short, everyday words. Right away, message her only about paid runs, cost or a leaked secret.
- All coding runs in Claude Code in the cloud, not on Vickey's PC. Never touch her checkout there.

## Spend few tokens (Vickey, 2026-12-26: "We are burning tokens like anything")

Most of the cost is re-reading context, not writing code: every subagent starts from zero, and a long session that has been
idle for over an hour is sent again in full.

- One story per session. When its PR is handed over, merged or parked, stop there (a builder comes back only for the reviewer's fixes); the next story gets a fresh session.
- Keep big output out of the context: pipe tests, logs and API answers through `tail`, `grep` or `--jq`; read the part of a
  file you need, not all of it.
- Start a subagent only for a pipeline step that calls for one, and give it the exact files, base and head, so it does not
  search again. Batch the fixes from one review into one coder and one re-check, not one per note.
- Do not poll, and do not wake on every GitHub notice. While CI or Codex is awaited, end the turn and look once when it
  should be done (CI: about 15 minutes). While a person is awaited, end the turn.
- A finished session is not woken again: a later check or reminder starts a fresh one, with the facts it needs.
- Between sessions, send results, blockers and questions only: no progress or repeat messages.
- Run the touched tests in the session and leave the full suite to CI.

## Environment

Always use the repo virtualenv — never bare `python`/`pip`:

```powershell
.venv\Scripts\python      # Windows
.venv/bin/python          # WSL / Linux / macOS
```

Setup on Linux (cloud sessions): `uv sync --locked --extra dev`. On Windows: `python -m venv .venv`, then `.venv\Scripts\pip install -e ".[dev]"` and
`.venv\Scripts\playwright install chromium`. Dependencies are locked in `uv.lock`;
CI installs with `uv sync --locked --extra dev`, so update deps via `uv lock --upgrade`
(editing `pyproject.toml` alone makes CI fail on a stale lock).

## Commands

The everyday set on Linux (cloud sessions). Everything else, and the Windows spelling, is in `docs/commands.md`.

```bash
GEMINI_API_KEY=fake-test-key .venv/bin/python -m pytest tests/api -q 2>&1 | tail -20      # one folder; -n 2 for two workers
GEMINI_API_KEY=fake-test-key .venv/bin/python -m pytest tests/api/test_ws_browser_frames.py -q -k parallel   # one test
.venv/bin/ruff check src tests evals --select E,F,W,I --ignore E501
.venv/bin/mypy && .venv/bin/mypy --platform win32                                 # CI checks both platforms
.venv/bin/python scripts/red_test_check.py --base origin/main                     # changed tests must fail on main's code
```

`addopts` in `pyproject.toml` deselects the `live_server`, `desktop_container`, `windows_runner` and `browser_e2e` tests;
CI runs them for $0.

## Architecture

One control loop serves both environments:

```
capture -> perceive -> decide -> execute -> verify -> recover
```

`AgentLoop` (`src/operon/agent/loop.py`, one large file) is the orchestrator. Each
`step_run()` call is one iteration; the API drives it, so runs are resumable and
pausable between steps. A step is a chain of stage methods (`_perceive_stage`,
`_decide_stage`, `_gate_stage`, `_execute_and_verify_stage`, `_recover_stage`, ...)
over a typed `StepContext` (`agent/step_context.py`, KAN-155). Broad `except` blocks in the
loop go through `AgentLoop._recovered()`, which logs and counts them per run
(`recovered_errors`); `OPERON_STRICT_ERRORS` (on in tests) re-raises bugs (KAN-158). Wiring is assembled in `src/operon/api/runtime/services.py`
(`build_browser_services` / `build_desktop_services`) — that is where backends,
executors, verifiers, and stores are chosen per environment. The desktop machine itself
comes from an environment provider (`src/operon/environments/`, `OPERON_ENVIRONMENT`,
default `live`; KAN-80, see `docs/environments.md`). `src/operon/core/paths.py`
resolves every artifact directory and honors the `OPERON_*_ROOT` env overrides. Settings
are one typed object, `get_settings()` in `src/operon/core/settings.py` (KAN-157): read fields
there, never `os.getenv`; it is checked at startup and saved per run as `settings.json`. Process
state (the agent loops, desktop provider, live-view references, CDP browser manager, operator
controls) lives on one `OperonRuntime` (`src/operon/core/runtime.py`, `current_runtime()`), and
each run's own state (override hint, auto-run task, start/finish times) on its `RunContext`
there (KAN-156): don't add module-level globals; tests patch `current_runtime()` fields.

`dashboard/` is Vercel's root directory, so don't move it.

Browser modes: **batch** launches an isolated Chromium (no CDP, no debug port); **observable**
owns CDP on port 9222 and streams JPEG frames over `/ws/stream`.

## Invariants

These are load-bearing — violating them silently breaks the agent.

- **Hybrid, the model picks; pixels are the default and the fallback (KAN-269, RFC 0004).** Operon has
  three ways to act: code (files, and shell when `OPERON_TOOLS=all`), screen structure (read the controls on
  screen, act on them by id) and pixels (screenshot plus coordinates). The model chooses per step;
  the loop never chooses for it. Pixels stay the fallback for any app that shows little structure.
  Every action, whichever way, goes through the same safety gates and run logs as a click.
  With default settings nothing changes: structure ships behind an env flag that starts off, as
  model-called tools (RFC 0004). Whether that flag is on or off, structure never enters the
  perception/policy path (no DOM, CSS selector, XPath, accessibility tree or Playwright `locator()`
  there), and `tests/test_invariants.py` keeps enforcing that statically.
  Structure is read only inside the structure tools and their executor-side backends
  (browser page structure, Linux AT-SPI, Windows UIA; the backends live outside `agent/perception`,
  `agent/policy` and `agent/backends`, which the invariant test scans). Policy, loop and prompts never
  read structure themselves, and no code outside those places may depend on it. Visual servo and the
  other gates apply to an act-by-id as to a click, unless the story that builds it (KAN-270) says
  otherwise in an RFC update.
  One more executor-side read runs even with the flag off (KAN-553): whether the focused field is a password or
  card field, only to mask records.
  Improving perception is still the fix for bad pixel targeting.
- **One harness: the thin harness (KAN-183).** The Full harness (rules, guards, step critic,
  retries) was removed. `agent/policy/thin.py` is the only policy: the model's action is never
  replaced, retried or reset by the loop, and its own "done" ends the run. Fix failures by
  improving what the model sees or the executor, not by adding rules or guards around the model.
  The safety gates (trust gate, OCR trust gate, file guard, permission modes, confidence gate,
  coordinate-thrash pause, max steps, dollar and time limits, word-only stop, cut-off pause, secret-type gate, visual servo, intent check) are not part of the harness and stay.
- **No scenario hardcoding.** Never branch on a specific site, task, or benchmark
  in core policy.
- **Atomic TYPE.** The executor merges focus+type into one call. Policy must never
  emit a CLICK immediately followed by a TYPE on the same element.
- **Visual servo.** On the desktop executors (`DesktopExecutor` and `LinuxDesktopExecutor`;
  the browser executor has none; OSWorld runs its own fixed-threshold check on clicks and drag starts, and lets through a spot that was already the same blank in the model's screenshot), `_region_has_content()` runs before every click and every drag start with an
  adaptively calibrated threshold. Never bypass it.
- **Verification states.** SUCCESS / FAILURE / UNCERTAIN / PENDING /
  PROGRESSING_STABLE / STABLE_WAIT. The thin harness's `OwnDoneVerifier` emits SUCCESS, FAILURE
  and UNCERTAIN; PENDING, PROGRESSING_STABLE and STABLE_WAIT are no longer emitted by any
  verifier, and their handlers were removed. The values are kept only so old reports load.
- **Lazy `ws_stream`.** Never import `ws_stream` at module load in `browser/manager.py`
  — use the `_ws_stream()` accessor to avoid a circular import.
- **Experimental work ships behind an env flag defaulting to off.** Follow the
  `OPERON_SETTLE_DETECT`, `OPERON_CHANGE_NOTE` pattern (the trust gate graduated to on by default); larger proposals
  get an RFC in `docs/rfcs/`.
- **`.env.example` is a contract.** Every variable in it must actually be read by
  code in `src/`, and new settings must be added there (and to `Settings`).

## Lessons

Mistakes caught in review, by Codex, or by a failed run, one line each. The long lists are not loaded by themselves:
before you change code, `grep -n -i` the list for that folder for the function, the feature and the topic you touch
(for example `scroll`, `mask`, `retry`), and read the lines that match.

| Code | Lesson file |
|---|---|
| `src/operon/agent/`, `clients/`, `prompts/`, `models/` | `docs/lessons/agent.md` |
| `src/operon/api/` | `docs/lessons/api.md` |
| `src/operon/executor/`, `src/operon/browser/` | `docs/lessons/executor.md` |
| `src/operon/environments/`, `docker/` | `docs/lessons/environments.md` |
| `scripts/` | `docs/lessons/scripts.md` |
| `evals/`, `dashboard/` | `docs/lessons/evals.md` |
| `src/operon/core/` and modules directly in `src/operon/` | `src/operon/core/CLAUDE.md` |
| `src/operon/store/` | `src/operon/store/CLAUDE.md` |
| `.github/` and `infra/` | `.github/CLAUDE.md` |
| `tests/` | `tests/CLAUDE.md` |

A PR that fixes such a mistake adds its lesson at the end of the file for the code it is about (only a lesson for the whole
repo or for `docs/` goes below), or, if code can check it, a guard in `tests/test_invariants.py`. Lines marked
[guarded: ...] name that guard; [drift check: ...] names a test that only catches honest drift. Where another file says
`CLAUDE.md` "Lessons", it means this section and the files it lists.

The red-test check counts a changed file under `src/`, `scripts/`, `evals/` or `.github/` as code, lesson files there
too, so a PR that adds a lesson in one and whose changed tests pass on main by design needs the `no-red-test` label,
with the reason in its body.

For the whole repo:

- A changed default (no Win+D on your own PC) silently took the clean screen from the live desktop benchmarks -> when a default changes, find every caller that relied on the old one and make it ask explicitly (KAN-205, #379).
- The pipeline skill was named here but never committed, so cloud story threads planned and coded everything in one Opus session (PRs 369-386) -> the skill lives in `.claude/skills/pipeline/` and every PR body records who did each step (#387, 2026-11-27).
- A review note quoted a Dependabot limit (no fix that needs a newer parent) that GitHub states only for other ecosystems, and a comment repeated it for npm -> read the per-ecosystem sentence in GitHub's docs before putting a docs claim in a comment (#416).
- Windows mypy passed a Windows-only `subprocess` constant inside a conditional expression, and Linux CI's Type check failed (KAN-281, #492) -> branch on `sys.platform` with an if statement, which mypy narrows per platform, and run `mypy --platform linux` on platform code before pushing; CI's Type check job is the Linux guard [guarded for Windows-only code: `tests/ci/test_nightly_ci.py::test_the_type_check_job_also_checks_windows_code`].
- A review caught new `noqa` and `type: ignore` suppressions added to make CI pass -> fix the type or the code instead; never add a suppression that hides a CI rule (#498, KAN-367) [guarded for dead, blanket and config-level suppressions (pyproject keys, mypy.ini, nested ruff.toml or pyproject.toml, extra flags on CI's mypy commands, a noqa naming RUF100 or PGH004, any nosec): `tests/test_suppressions.py`; a new live noqa still needs review].
- A status record shared by parallel helpers of one kind was cleared by the first to finish -> give each run its own key (#824, KAN-653).

## Dev workflow (Claude plans, Haiku scans, Sonnet codes)

For any code change follow the `pipeline` skill (`.claude/skills/pipeline/SKILL.md`): Claude (Opus) plans, Haiku scanners
find, Sonnet `coder` subagents write the code in worktrees, the read-only `lookalike` agent looks for the same problem
elsewhere (not on a docs-only PR), Codex reviews. A needs-vickey PR that touches paid runs, costs or the merge check
also gets a verifier, then one Fable review. The main session does not edit code,
except under the light pipeline: a bug fix in one file plus its test (a Lessons line does not count), no scanners or coders.
A story that fixes a failure found in a paid run adds a free check that fails without the fix, named on the PR's
"Free guard:" line (KAN-252).

Worktrees have no `.venv` of their own and the editable install points at the main checkout's
`src/`, so in a worktree run the main checkout's venv by absolute path, from the worktree root, with `PYTHONPATH=src` (PowerShell:
`$env:PYTHONPATH = "src"`) so tests import the worktree's code.
Coder worktrees branch from the default branch (`main`), not from the session's current branch, so for work on an
unmerged branch tell the coder to check that branch out in its worktree first.

## Runtime artifacts

Runs write to `.var/runs/<run_id>/` (`~/.operon/runs/<run_id>/` when installed with pip) (screenshots, model I/O, policy decisions,
execution traces, logs) — gitignored, and **screenshots capture the whole screen**,
so review before sharing. Legacy `runs/`, `.browser-artifacts/`, `.desktop-artifacts/`
paths still appear in old logs and tests.

Never commit anything under `.claude/` except `.claude/agents/` and `.claude/skills/pipeline/` (the shared subagent definitions and the pipeline skill, see Dev workflow) —
the rest is gitignored and personal.

## Testing conventions

New behavior needs a test that runs
without a live server or a real screen — if that's genuinely impossible, mark it
`@pytest.mark.live_server` and keep the code path thin, since CI runs only the two `live_server` files.
`OPERON_TEST_SAFE_MODE=true` skips display baseline and servo calibration.

## Commits

Short imperative subjects with a prefix: `Fix:`, `Feat:`, `Docs:`, `CI:`, `Chore:`,
`Refactor:`, `Test:`. One line, specific.
