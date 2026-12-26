# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Operon is a vision-first computer-use agent: it drives browsers and desktop apps
from pixels by default, and is becoming a hybrid one (code, screen structure, pixels; the model picks, see the
first invariant and `docs/rfcs/0004-hybrid-structure-tools.md`). See `AGENTS.md` for contributor conventions and `docs/architecture.md`
for the long-form design. Standing rules and infrastructure notes for any Claude Code session (cloud or terminal) are in
`docs/CLAUDE-CODE-REFERENCE.md`, imported here so it loads every session.

@docs/CLAUDE-CODE-REFERENCE.md

All coding runs in Claude Code in the cloud (claude.ai/code), not on Vickey's PC (Vickey, 2026-12-18). The playbook,
imported here, holds the session limits, the story-to-merge steps, gate gotchas, Jira and Dependabot rules;
`docs/local-setup.md` is only for when she works in her own checkout on the PC.

@docs/local-playbook.md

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

The everyday set on Linux (cloud sessions); any other command below works there too with `.venv/bin/` in place of
`.venv\Scripts\` and `GEMINI_API_KEY=fake-test-key` in front in place of the `$env:` line:

```bash
GEMINI_API_KEY=fake-test-key .venv/bin/python -m pytest tests/api -q              # one folder; add -n 2 to use two workers
GEMINI_API_KEY=fake-test-key .venv/bin/python -m pytest tests/api/test_ws_browser_frames.py -q -k parallel   # one test
.venv/bin/ruff check src tests evals --select E,F,W,I --ignore E501
.venv/bin/mypy && .venv/bin/mypy --platform win32                                 # CI checks both platforms
```

The full list, as typed on Windows:

```powershell
# Run the API
.venv\Scripts\python -m uvicorn operon.api.server:app --host 127.0.0.1 --port 8080
# Front door (KAN-89): starts the API; one task here, or sent to a running API
.venv\Scripts\operon serve
.venv\Scripts\operon run "task" [--desktop] [--url URL] [--mode ask|risky|auto] [--review-plan]
.venv\Scripts\operon run --request "task"
.venv\Scripts\operon open [--run RUN_ID]   # KAN-389: open the Run room page (start and watch a run) in the browser; the key goes in the URL fragment, never printed
.venv\Scripts\operon app [--port N] [--start-with-windows on|off]   # KAN-405: the Run room in its own pywebview window (pip install operon-agent[app]); starts and stops the API on loopback
# KAN-103 part 2 (OPERON_SECRETS=on): the model types {{secret:NAME}} and never sees the value; the value is asked for hidden
.venv\Scripts\operon secrets set NAME     # also: operon secrets list (names only) / operon secrets rm NAME; see docs/secrets.md
.venv\Scripts\operon keys set NAME        # KAN-186: model API key in the OS credential store (Windows Credential Manager); also: keys list / keys rm NAME / keys import; see docs/secrets.md
.venv\Scripts\operon envs      # KAN-80: list desktop run environments and whether each is ready here

# Offline test suite (no network, no browser)
$env:GEMINI_API_KEY = "fake-test-key"; .venv\Scripts\python -m pytest tests -q
# One file or one test (tests/conftest.py sets the safe-mode, strict-errors and no-auth env defaults)
$env:GEMINI_API_KEY = "fake-test-key"; .venv\Scripts\python -m pytest tests/api/test_ws_browser_frames.py -q -k parallel

# Free desktop end-to-end (KAN-166; CI job "Desktop (Linux container)"): real loop + real XFCE desktop
# in Docker, scripted model ($0). Needs Docker; deselected by default.
$env:GEMINI_API_KEY = "fake-test-key"; .venv\Scripts\python -m pytest tests/desktop_e2e -m desktop_container -o addopts=""

# Free Windows runner e2e (KAN-285): the same real loop on the real desktop of the machine it runs on, scripted model ($0).
# Needs a real interactive Windows desktop (GitHub's windows-latest has one); runs in CI job "Desktop (Windows runner)"; deselected by default.
$env:GEMINI_API_KEY = "fake-test-key"; .venv\Scripts\python -m pytest tests/desktop_e2e_windows_runner -m windows_runner -o addopts=""
# Free browser end-to-end: real loop + real NativeBrowserExecutor on headless Chromium against a local
# fixture site, scripted model ($0, ~3 min). Needs Playwright's Chromium; deselected by default.
$env:GEMINI_API_KEY = "fake-test-key"; .venv\Scripts\python -m pytest tests/browser_e2e -m browser_e2e -o addopts=""

# Free WebArena-Verified check (KAN-496; workflow "Check WebArena on the real site (free)"): the real shop admin site in
# Docker, real Chromium, real `operon run`, the official checker, scripted model ($0). Needs Docker and the checker's own
# venv, made as the workflow makes it (evals/webarena_checker_requirements.txt).
$env:GEMINI_API_KEY = "fake-test-key"; .venv\Scripts\python -m evals.webarena_free --checker-python .checker-venv\Scripts\python.exe

# Free check of the five sanity tasks (KAN-526; workflow "Check the sanity tasks with scripted answers (free)"): OSWorld's
# docker desktop (Linux with KVM and Docker, set up by scripts/sanity-setup.sh), real `operon run`, scripted model ($0).
# In OSWorld's Python: PYTHONPATH=<this checkout> python -m evals.sanity_free --osworld-repo OSWorld --operon-python <Operon's python>

# Offline eval: scripted scenarios through the real loop (evals/); report table
$env:GEMINI_API_KEY = "fake-test-key"; .venv\Scripts\python -m evals

# Dashboard API route tests (KAN-261; CI job "Scripted evals"): node:test with a fake database, no network
npm ci --ignore-scripts --prefix dashboard; npm test --prefix dashboard

# Live smoke: a few real browser tasks against a running API (real GEMINI_API_KEY)
.venv\Scripts\python -m evals.live_smoke

# Paid runs are public benchmarks only (KAN-184, KAN-263, KAN-483, KAN-496, KAN-497): OSWorld, OSWorld 2.0, Online-Mind2Web, WebArena-Verified (shop admin), WebGames, grounding and Windows Agent Arena (osworld-v2-bench.yml, waa-bench.yml and osworld-full-bench.yml, one part of OSWorld's full list, by hand). Benchmarks, judge check, /bench PR-comment syntax, repo secrets and the eval dashboard:
# see evals/CLAUDE.md. Benchmarks cost real credits: run only when asked, and name the run by cell
# when asking Vickey: "Gemini · OSWorld · 25 tasks · once, about $X".
# The one exception (Vickey, 2026-12-24, KAN-526): the sanity test, five tasks of our own on real models (sanity.yml, by
# hand). It is that day's one paid run, needs Vickey's OK and Approve each time, and is never on the leaderboard.

# Lint (exactly what CI runs)
.venv\Scripts\ruff check src tests evals --select E,F,W,I --ignore E501

# Red test (KAN-280; CI "Tests fail without the fix"): the PR's changed tests must fail on main's code
.venv\Scripts\python scripts/red_test_check.py --base origin/main

# Type check (KAN-159; CI "Type check" job). Every module is checked (KAN-256 emptied the
# ignore_errors baseline; don't add one back). Coverage: add --cov to the pytest command.
.venv\Scripts\mypy
# CI runs both platforms; bare mypy on Windows is win32, so also check Linux:
.venv\Scripts\mypy --platform linux

# Workflow lint (KAN-319; CI job "Workflow lint", a required check): the CI job runs only actionlint over every workflow
# (two kinds of known actionlint misreading, ignored per file in `.github/actionlint.yaml`). The gate's workflow drift tests
# (the four non-paid workflows name no paid-run environment or model key) run in CI's Test job; the pytest line below is the same check, run locally.
uvx --from actionlint-py==1.7.12.25 --with shellcheck-py==0.11.0.1 actionlint -shellcheck shellcheck
$env:GEMINI_API_KEY = "fake-test-key"; .venv\Scripts\python -m pytest tests/ci/test_pr_gate.py -q -k "workflow"

# Security checks (the Security workflow, KAN-34); each is a CI check on every PR
uvx zizmor==1.32.0 --offline --no-progress --min-severity medium .github/workflows
uv export --locked --all-extras --no-hashes --no-emit-project -o $env:TEMP\requirements.txt   # then:
uvx pip-audit==2.10.1 -r $env:TEMP\requirements.txt --no-deps --disable-pip --ignore-vuln CVE-2026-137940   # temporary, until a fixed Pillow is out (KAN-436)
uvx --python 3.14 bandit==1.9.4 -r src -ll -q -b .bandit-baseline.json -f txt   # baseline compare needs Linux/WSL (forward-slash paths)
npm audit --prefix dashboard --package-lock-only --audit-level=high
gitleaks git --no-banner --redact .      # git mode is the authoritative check (what CI runs); `gitleaks dir` skips allowlisted paths whole and scans .claude/worktrees and __pycache__ copies, so don't rely on it
```

`addopts` in `pyproject.toml` auto-deselects the `live_server`, `desktop_container`,
`windows_runner` and `browser_e2e` tests (run those with `-o addopts=""` as above). The `live_server` tests in
`tests/integration/test_e2e_quick_tasks.py` and `test_bug_fixes_verification.py` need only a local API and no model
call: CI's "Live server tests" job starts the API itself and runs them (KAN-286; it sets `OPERON_E2E_REQUIRE_SERVER=true`, so a missing API fails instead of skipping). The two `live_server` files above are the only `live_server` suite.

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
  Improving perception is still the fix for bad pixel targeting.
- **One harness: the thin harness (KAN-183).** The Full harness (rules, guards, step critic,
  retries) was removed. `agent/policy/thin.py` is the only policy: the model's action is never
  replaced, retried or reset by the loop, and its own "done" ends the run. Fix failures by
  improving what the model sees or the executor, not by adding rules or guards around the model.
  The safety gates (trust gate, OCR trust gate, file guard, permission modes, confidence gate,
  coordinate-thrash pause, max steps, word-only stop, secret-type gate, visual servo, intent check) are not part of the harness and stay.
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

Mistakes caught in review, by Codex, or by a failed run, one line each, kept in the `CLAUDE.md` of the folder they are
about. Before you change or review a folder, read its file: Claude Code loads it by itself only once it works with files
in that folder, and a test's lessons may sit with the code it tests.

- `src/operon/agent/CLAUDE.md`: the agent loop, gates, done checks, model clients and prompts (`src/operon/agent/`, `src/operon/clients/`, `src/operon/prompts/`, `src/operon/models/`)
- `src/operon/api/CLAUDE.md`: the API routes, Run room, observer, front door and exports (`src/operon/api/`)
- `src/operon/executor/CLAUDE.md`: the browser and desktop executors, input and screenshots (`src/operon/executor/`, `src/operon/browser/`)
- `src/operon/environments/CLAUDE.md`: the run environments: OSWorld, Windows Agent Arena, guests and VMs (`src/operon/environments/`, `docker/`)
- `src/operon/core/CLAUDE.md`: shared code: secrets and masking, URLs, keys, usage cost, and the CLI (`src/operon/core/`, the modules directly in `src/operon/`)
- `src/operon/store/CLAUDE.md`: run state, the run log and memory (`src/operon/store/`)
- `scripts/CLAUDE.md`: the merge gate, review scripts, red-test check and VM scripts (`scripts/`)
- `.github/CLAUDE.md`: workflows, Dependabot and the cloud setup they use (`.github/`, `infra/`)
- `evals/CLAUDE.md`: benchmarks, replays, the dashboard and its import (`evals/`, `dashboard/`)
- `tests/CLAUDE.md`: writing tests that hold on every machine (`tests/`)

A PR that fixes such a mistake adds its lesson at the end of the file for the code it is about (only a lesson for the
whole repo or for `docs/` goes below), or, if code can check it, a guard in `tests/test_invariants.py`. Lines marked [guarded: ...] name
that guard; [drift check: ...] names a test that only catches honest drift. Where another file says `CLAUDE.md`
"Lessons", it means this section and the files it lists. The red-test check counts a changed
file under `src/`, `scripts/`, `evals/` or `.github/` as code, these files too, so a PR that adds a lesson there and
whose changed tests pass on main by design (a new guard, say) needs the `no-red-test` label, with the reason in its body.

For the whole repo:

- A changed default (no Win+D on your own PC) silently took the clean screen from the live desktop benchmarks -> when a default changes, find every caller that relied on the old one and make it ask explicitly (KAN-205, #379).
- The pipeline skill was named here but never committed, so cloud story threads planned and coded everything in one Opus session (PRs 369-386) -> the skill lives in `.claude/skills/pipeline/` and every PR body records who did each step (#387, 2026-11-27).
- A review note quoted a Dependabot limit (no fix that needs a newer parent) that GitHub states only for other ecosystems, and a comment repeated it for npm -> read the per-ecosystem sentence in GitHub's docs before putting a docs claim in a comment (#416).
- Windows mypy passed a Windows-only `subprocess` constant inside a conditional expression, and Linux CI's Type check failed (KAN-281, #492) -> branch on `sys.platform` with an if statement, which mypy narrows per platform, and run `mypy --platform linux` on platform code before pushing; CI's Type check job is the Linux guard [guarded for Windows-only code: `tests/ci/test_nightly_ci.py::test_the_type_check_job_also_checks_windows_code`].
- A review caught new `noqa` and `type: ignore` suppressions added to make CI pass -> fix the type or the code instead; never add a suppression that hides a CI rule (#498, KAN-367) [guarded for dead, blanket and config-level suppressions (pyproject keys, mypy.ini, nested ruff.toml or pyproject.toml, extra flags on CI's mypy commands, a noqa naming RUF100 or PGH004, any nosec): `tests/test_suppressions.py`; a new live noqa still needs review].

## Dev workflow (Claude plans, Haiku scans, Sonnet codes)

For any code change, small ones too, follow the `pipeline` skill (`.claude/skills/pipeline/SKILL.md`, `/pipeline <task>`):
Claude (Opus) plans, Haiku scanners find, Sonnet `coder` subagents write the code (in isolated worktrees).
The read-only `lookalike` agent runs on every PR and lists other places that do the same kind of thing as the change (KAN-242).
Codex is the independent review for a low-risk or risky PR (Vickey, 2026-12-08). A needs-vickey PR also gets a verifier (any model) and a Fable review before an agent merges it.
A story that fixes a failure found in a paid run adds a free check that fails without the fix: a scripted scenario in `evals/scenarios.py`, or, for an executor fix, the failing task's recording `evals/recordings/osw_*.json` with `expected_score`; the PR body names it on a "Free guard:" line (KAN-252). A PR that fixes no paid-run failure needs no such line ("n/a" is also fine).
(Codex coded from 2026-12-06 to 2026-12-08; Vickey, 2026-12-08: back to the Sonnet coder. Codex still reviews every PR.)
The main session does not edit code, except under the light pipeline: a bug fix that changes one file (plus its test)
may skip the scanners and coders, and the main session writes it (a Lessons line for it does not count as a
second file); the red test and the real $0 check still run
(Vickey, 2026-11-30, to cut token use). Fable reviews only needs-vickey PRs (Vickey, 2026-12-06). Each PR body names who did each step ("Who did what").
Every claim to Vickey (chat, PR body, Jira comment, review verdict) names its source (link, command output, `file:line`, test run) or says "not checked" (KAN-334).

**Merging (Vickey, 2026-11-26: "Every PR can auto-merge but no paid runs without my explicit approval").** This is the
full rule; AGENTS.md and docs/CLAUDE-CODE-REFERENCE.md point here.
- A PR may merge once every automated check is green (`REQUIRED_CHECKS` in `scripts/pr_gate.py`: every job in `ci.yml`,
  `security.yml` and `red-test.yml` that runs on a PR; a test keeps the list complete. "Desktop (Linux container)", "Desktop (Windows runner)", "Browser end to end (Chromium)", "Live server tests" and "Scripted evals" run on every PR and are required; "Nightly report" never runs on a PR), every Codex finding is answered (at most 3 Codex rounds, then park the PR, see below; the Codex review after a Fable fix commit does not count; see the pipeline skill), its description has a "Real check:" line whose link is a successful workflow run or job of the head commit, or a comment that embeds one (KAN-298), and Codex's review of the head has no unresolved findings, or, on a low-risk or risky PR, a clean backup review of that head against main when Codex has not completed a review of it (KAN-337). A needs-vickey PR no longer waits for Vickey (2026-12-21): its story thread merges it by hand after the verifier and Fable pass, see "Needs-vickey PRs merge without Vickey" below. The gate does not require the operon-verifier app's "Operon verifier" or "Operon top review" check runs: the PC that posts them cannot stay on, so an ordinary PR merges on green required checks and a clean Codex review (Vickey, 2026-12-18). A comment does not count as that review. A failed or still-running check of either name still blocks, like any other check.
- The PR gate (`.github/workflows/pr-gate.yml`, `scripts/pr_gate.py`, KAN-216/KAN-227) labels each PR `low-risk`,
  `risky` or `needs-vickey` (the PRs the gate never merges, which get a verifier and a Fable review and are then merged by hand: every workflow and action file except an edit to the four non-paid workflows, the paid-run machinery, the merge check, any `.claude/` file, the code owners file and the Terraform in `infra/`, see the Paid-run exception below), and merges ready `low-risk` and `risky` PRs itself when the repo variable `OPERON_AUTO_MERGE`
  is `on` (it is). It leaves out the `Vercel` commit status on a PR that changes no file under `dashboard/` and no Vercel config file, and counts it when it cannot see the whole file or status list (KAN-320). The gate does the merging; agents never merge by hand, except that a story thread may run
  `gh pr merge --squash --match-head-commit <sha>` only while no open `auto-work-paused` issue exists, the gate has posted its "would merge" note
  (`<!-- operon-gate-trial: <head sha> -->`) for that exact head, the PR is not labelled `needs-vickey`, Codex is clean on that head (or a clean backup review stands in), the PR description has a "Real check:" line whose link is a run or job of that head (or a comment embedding one), the branch does not conflict with main, and the thread
  has first run main's `scripts/pr_gate.py classify` on the PR's files itself and got `low-risk` or `risky` (a same-repo
  PR's own CI could post a fake note or remove labels, so the note and labels alone prove nothing). A fork PR is
  never merged by the gate. Never enable GitHub's own auto-merge (it is off repo-wide): it only waits for required
  checks and skips the Real check, Codex, and the other gate rules. A `needs-vickey` PR is merged by hand only with `gh pr merge --squash --match-head-commit <sha>` and only when: no open `auto-work-paused` issue exists, the verifier and Fable both passed that exact head, Codex's review of that head is clean with every finding answered, the comment below is posted, every required check is green on that head, the description has a "Real check:" line whose link is a run or job of that head, and the branch does not conflict with main. The gate's would-merge note and a `low-risk` or `risky` classify result do not apply to it (KAN-336).
- **Code owner review (KAN-343).** `.github/CODEOWNERS` names Vickey for every needs-vickey path (a drift test keeps it in step with the gate), and once she turns on code owner review in main's ruleset GitHub blocks every merge of such a PR, by an agent, a bot or the gate, until she approves its head commit. She decided not to turn it on (2026-12-19, KAN-343: "its unnecessary"), and it has to stay off for the rule below to work. Agents never approve a PR and never use a bypass.
- While an open issue labelled `auto-work-paused` exists (Vickey wrote "pause"), the gate merges nothing and posts no would-merge or real-check notes, so no PR merges, and no agent merges by hand, even with an earlier would-merge note.
- **Ordinary PRs never wait for Vickey (Vickey, 2026-12-18: "ordinary should not come to me").** The gate merges a PR that main's `scripts/pr_gate.py classify`
  labels `low-risk` or `risky` itself, without asking her, once CI is clean (every required check green on the head) and
  Codex is clean on the head with every finding answered (her words: "ordinary PRs can merge once CI and Codex are
  clean"), the "Real check:" and "Who did what" lines are filled, mergeable_state is clean and no `auto-work-paused` issue is open.
  The PC verifier does not have to be on. Nothing here allows a paid run.
- **Needs-vickey PRs merge without Vickey (Vickey, 2026-12-21: "needs-vickey can be merged too without me").** Only her
  "merge" step is gone; every check and review stays. The gate still never merges these, so the story thread merges the
  PR by hand under the conditions above. Right before that it must post a one-line comment on the PR that quotes Vickey's standing OK ("needs-vickey can be merged too without me", 2026-12-21) and links the verifier PASS, the Fable PASS and the green run for that head (KAN-336).
  This replaces her per-PR "merge" everywhere it is still written.
  Merging starts no paid run: every paid job still waits for her Approve in `paid-runs`. One kind of PR still
  waits for her own "merge", because it is about paid runs: one that removes or weakens that Approve step or the no-paid-run
  rule, or raises a cost cap. The verifier and Fable each say in their verdict whether the PR does that.
- Fable reviews only needs-vickey PRs (Vickey, 2026-12-06), and so does the verifier, which can be any model (Vickey, 2026-12-08). needs-vickey PRs are still never merged by the gate. The story-thread verifier and Fable are the review before the story thread merges those. The auto-merge gate for a low-risk or risky PR does not require the operon-verifier app's check runs. A plain risky PR merges on Codex's clean review of the head, or on a clean backup review of that head against main when Codex has not completed a review of it (KAN-337). A comment does not count as that review. The needs-vickey review is in a fresh session that is
  not the coordinator and did not write or verify the change, so someone checks on Vickey's behalf. Post its verdict on
  the PR verbatim, with the marker, in its own comment. That Fable verdict comment is what the hand merge relies on; the auto-merge gate does not trust it. Fix what it finds; once it passes on the head, post
  `<!-- operon-top-review: PASS <full head sha> -->` in that comment. Run the review once, at the end, on the final commit, not after every fix (Vickey,
  2026-11-30). If fixing its notes needs a new commit, re-run the verifier, a Codex review (the gate needs one on the
  head) and one more review on the new head. If that second review or its Codex review still finds problems, park
  the PR instead of starting another round. Any other new commit also needs a new review.
- **Park a PR, don't ping (Vickey, 2026-12-21: "Only bug me for paid runs").** When a review limit is reached with findings left, post one
  comment on the PR listing them, turn it back to a draft, leave the Jira story In Review, and go on with other work. It shows up in the next scheduled report.
- **Paid-run exception (label `needs-vickey`).** Only a PR that could start or change a paid run, change the merge
  check, or change a Claude Code config file waits for Vickey, and so does a change to the cloud infrastructure paid
  runs use (`infra/`) (Vickey, 2026-11-26; shrunk 2026-11-30, "Yes": script and eval changes that cannot start
  or fund a paid run still auto-merge, and the verifier and Fable review only needs-vickey PRs, so they do not wait for either review). Since 2026-12-21 "waits for Vickey" in this list means: the gate does not merge it, and it needs the verifier, Fable and the hand merge described above, not her "merge".
  - Waits for Vickey (`needs-vickey`): `.github/workflows/**` and `.github/actions/**` (a rename into or out of them
    too), every one, whatever its text (a text check of workflow YAML kept missing tricks, so none is approved by
    scanning it), except an edit to the four non-paid workflows (`ci.yml`, `security.yml`, `red-test.yml`,
    `dashboard-data.yml`, `WORKFLOWS_FREE` in `scripts/pr_gate.py`), which is risky (Vickey,
    2026-12-02: they run no paid job, and every paid job waits for her Approve in the `paid-runs` environment; adding,
    removing or renaming one still waits); every file in a `.claude/` folder at any depth (plain agent definitions and skill files too: `.github/CODEOWNERS` owns the whole folder, KAN-343), and any `.mcp.json`; the merge check (`scripts/pr_gate.py`, `scripts/gate_common.py`, `scripts/post_review_check.py`, `tests/ci/test_pr_gate.py`, `docs/verifier-app.md`); the code owners file (`.github/CODEOWNERS`, and `CODEOWNERS` or `docs/CODEOWNERS` if one is added, KAN-343); `evals/**` except
    JSON recordings under `evals/recordings/`, an edit to a free module (`EVALS_FREE` in `scripts/pr_gate.py`: the
    offline `evals/harness.py`, `scenarios.py`, `scripted_recordings.py`, `__main__.py`, and the old own-suite runners
    no paid workflow runs, `live_hybrid_bench.py`, `live_smoke.py`, `live_view_check.py`; `live_desktop_bench.py`
    waits, a runner script runs it by hand; running one with a real key still needs Vickey's OK) and an edit to a
    report helper (`evals/replay.py`, `evals/failure_cause.py`; paid eval modules import them but they set no cost or
    model); the free ones are `risky`;
    any other eval module (`evals/__init__.py`, the task files, `live_bench.py`, OSWorld, grounding) and every added
    eval file waits; `scripts/**` except an edit to `scripts/red_test_check.py` (`risky`); a Markdown file (`.md`) under
    `evals/`, `infra/` or `scripts/` is `risky` whatever the change (it cannot run; for a rename both names must be
    Markdown, and not in a dot folder such as a nested `.claude/`); cost caps, model prices, ids, defaults and settings
    (`src/operon/models/usage.py`, `src/operon/models/catalog.py`, `src/operon/core/settings.py`,
    `src/operon/agent/backends/model_adapter/registry.py`, `src/operon/agent/backends/model_adapter/models.yaml`,
    `src/operon/api/runtime_config.py`, `src/operon/api/runtime/services.py`, `src/operon/clients/**`,
    `src/operon/agent/backends/model_adapter/transports/**`, `src/operon/api/run_usage.py`, the run cost totals; `observer.py` is `risky`, as it only shows the totals
    `run_usage.py` computes and cannot change them, and so is `run_outcome.py`, the done label it shows); cloud infrastructure
    (`infra/**`, the Terraform and VM startup script: merging creates nothing, but it sets what the paid machines cost
    and may reach, KAN-279); a package with the same name as any listed `.py` file (`usage/` next to `usage.py`); any
    PR with 3000 or more changed files (the file list may be cut short).
  - No `.claude/` file is read or judged by its text: every one is `needs-vickey` since KAN-343, because CODEOWNERS owns the
    folder and the gate stays in step with it.
  - Risky, not Vickey: other GitHub settings files (`dependabot.yml`, issue and PR
    templates), the rules files (`CLAUDE.md`, `AGENTS.md`, `docs/CLAUDE-CODE-REFERENCE.md`, any `CLAUDE.md` or
    `AGENTS.md` in a subfolder), and the free
    evals and script edits above.
  - When unsure, or when a file cannot be read, it is `needs-vickey`. A `low-risk` label never overrides this.
- **No paid run without Vickey's explicit OK for that run and its cost:** no `/bench` comment, no manual start of
  `benchmark.yml`, `grounding.yml`, `osworld-bench.yml`, `osworld-v2-bench.yml`, `waa-bench.yml`, `osworld-full-bench.yml`, `mind2web.yml`, `webarena.yml`, `webgames.yml` or `sanity.yml`, no local run with a real model key, and no PR whose own CI
  would use a model key. Approval is per PR and per run: an earlier "merge", a "yes" to another question, a green check,
  a clean Codex review or a reviewer PASS do not count. Every paid job runs in the `paid-runs` environment and waits for
  Vickey's Approve in GitHub (KAN-282); an agent never approves a waiting `paid-runs` run (no pending_deployments call, no
  bypass), even with her OK for the run. Until agents move to their own account (KAN-343) they act as Vickey's account, so the Approve button is a hard stop against a
  run starting by accident and a notification to her, but an agent's token could still approve through the API; the
  no-approve rule is what stops that. After the move only Vickey is a required reviewer of `paid-runs`, so an agent cannot approve. An agent never changes the `paid-runs` environment (reviewers, branch rule, bypass,
  secrets) and never adds a model key as a repo secret.
- Marker comments come from the same account that opens PRs, so they are only as trustworthy as the review behind them.
  Gate merges use `GITHUB_TOKEN` and start no push CI, so the `start-main-ci` job starts `ci.yml` on `main` after a sweep that merged, unless a full run already covers that commit (KAN-283). The gate deletes the branch of a same-repo PR it merged, except `main`, a branch another open PR uses as head or base, or one that moved after the merge (KAN-381).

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
