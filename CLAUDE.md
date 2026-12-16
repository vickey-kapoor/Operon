# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Operon is a vision-first computer-use agent: it drives browsers and desktop apps
from pixels by default, and is becoming a hybrid one (code, screen structure, pixels; the model picks, see the
first invariant and `docs/rfcs/0004-hybrid-structure-tools.md`). See `AGENTS.md` for contributor conventions and `docs/architecture.md`
for the long-form design. Standing rules and infrastructure notes for any Claude Code session (cloud or terminal) are in
`docs/CLAUDE-CODE-REFERENCE.md`, imported here so it loads every session.

@docs/CLAUDE-CODE-REFERENCE.md

Coding now happens locally in Claude Code on Vickey's Windows PC (2026-12-11). The local playbook, imported here, holds the
PC limits, the story-to-merge steps, gate gotchas, Jira and Dependabot rules; first-time setup is `docs/local-setup.md`.

@docs/local-playbook.md

## Environment

Always use the repo virtualenv — never bare `python`/`pip`:

```powershell
.venv\Scripts\python      # Windows
.venv/bin/python          # WSL / Linux / macOS
```

Setup: `python -m venv .venv`, then `.venv\Scripts\pip install -e ".[dev]"` and
`.venv\Scripts\playwright install chromium`. Dependencies are locked in `uv.lock`;
CI installs with `uv sync --locked --extra dev`, so update deps via `uv lock --upgrade`
(editing `pyproject.toml` alone makes CI fail on a stale lock).

## Commands

```powershell
# Run the API
.venv\Scripts\python -m uvicorn operon.api.server:app --host 127.0.0.1 --port 8080
# Front door (KAN-89): starts the API; one task here, or sent to a running API
.venv\Scripts\operon serve
.venv\Scripts\operon run "task" [--desktop] [--url URL] [--mode ask|risky|auto]
.venv\Scripts\operon run --request "task"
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

# Free Windows e2e (KAN-93): real loop + real Windows desktop in Windows Sandbox (~2 min boot), scripted model ($0).
# Needs Windows Sandbox turned on; deselected by default. On an 8 GB PC run it alone (no other heavy
# processes) with $env:OPERON_SANDBOX_MEMORY_MB = "2048", or the sandbox closes before its guest starts.
$env:GEMINI_API_KEY = "fake-test-key"; .venv\Scripts\python -m pytest tests/desktop_e2e_windows -m windows_sandbox -o addopts=""
# Free Windows runner e2e (KAN-285): the same real loop on the real desktop of the machine it runs on, scripted model ($0).
# Needs a real interactive Windows desktop (GitHub's windows-latest has one); runs in CI job "Desktop (Windows runner)"; deselected by default.
$env:GEMINI_API_KEY = "fake-test-key"; .venv\Scripts\python -m pytest tests/desktop_e2e_windows_runner -m windows_runner -o addopts=""
# Free browser end-to-end: real loop + real NativeBrowserExecutor on headless Chromium against a local
# fixture site, scripted model ($0, ~3 min). Needs Playwright's Chromium; deselected by default.
$env:GEMINI_API_KEY = "fake-test-key"; .venv\Scripts\python -m pytest tests/browser_e2e -m browser_e2e -o addopts=""

# Offline eval: scripted scenarios through the real loop (evals/); report table
$env:GEMINI_API_KEY = "fake-test-key"; .venv\Scripts\python -m evals

# Dashboard API route tests (KAN-261; CI job "Scripted evals"): node:test with a fake database, no network
npm ci --ignore-scripts --prefix dashboard; npm test --prefix dashboard

# Live smoke: a few real browser tasks against a running API (real GEMINI_API_KEY)
.venv\Scripts\python -m evals.live_smoke

# Paid runs are public benchmarks only (KAN-184): OSWorld and grounding. Benchmarks, judge check, /bench PR-comment syntax, repo secrets and the eval dashboard:
# see evals/CLAUDE.md. Benchmarks cost real credits: run only when asked, and name the run by cell
# when asking Vickey: "Gemini · OSWorld · 25 tasks · once, about $X".

# Lint (exactly what CI runs)
.venv\Scripts\ruff check src tests evals --select E,F,W,I --ignore E501

# Red test (KAN-280; CI "Tests fail without the fix"): the PR's changed tests must fail on main's code
.venv\Scripts\python scripts/red_test_check.py --base origin/main

# Type check (KAN-159; CI "Type check" job). Baseline modules are listed in [tool.mypy] in
# pyproject.toml: fix one, delete it from the list. Coverage: add --cov to the pytest command.
.venv\Scripts\mypy

# Workflow lint (KAN-319; CI job "Workflow lint", a required check): actionlint over every workflow, then the
# gate's workflow drift tests (the four non-paid workflows name no paid-run environment or model key; two kinds of known actionlint misreading, ignored per file in `.github/actionlint.yaml`)
uvx --from actionlint-py==1.7.12.25 --with shellcheck-py==0.11.0.1 actionlint -shellcheck shellcheck
$env:GEMINI_API_KEY = "fake-test-key"; .venv\Scripts\python -m pytest tests/ci/test_pr_gate.py -q -k "workflow"

# Security checks (the Security workflow, KAN-34); each is a CI check on every PR
uvx zizmor==1.32.0 --offline --no-progress --min-severity medium .github/workflows
uv export --locked --all-extras --no-hashes --no-emit-project -o $env:TEMP\requirements.txt   # then:
uvx pip-audit==2.10.1 -r $env:TEMP\requirements.txt --no-deps --disable-pip
uvx --python 3.14 bandit==1.9.4 -r src -ll -q -b .bandit-baseline.json -f txt   # baseline compare needs Linux/WSL (forward-slash paths)
npm audit --prefix dashboard --package-lock-only --audit-level=high
gitleaks git --no-banner --redact .      # git mode is the authoritative check (what CI runs); `gitleaks dir` skips allowlisted paths whole and scans .claude/worktrees and __pycache__ copies, so don't rely on it
```

`addopts` in `pyproject.toml` auto-deselects the `live_server`, `desktop_container`,
`windows_sandbox`, `windows_runner` and `browser_e2e` tests (run those with `-o addopts=""` as above). The `live_server` tests in
`tests/integration/test_e2e_quick_tasks.py` and `test_bug_fixes_verification.py` need only a local API and no model
call: CI's "Live server tests" job starts the API itself and runs them (KAN-286; it sets `OPERON_E2E_REQUIRE_SERVER=true`, so a missing API fails instead of skipping). `test_live_execution.py` is the only
other `live_server` suite: it needs a real model key and a real Windows desktop, so **do not run it unless explicitly
asked**; it will drive the real mouse and keyboard:

```powershell
$env:OPERON_RUN_LIVE_SERVER_TESTS = "true"; .venv\Scripts\python -m pytest tests/integration/test_live_execution.py -m live_server -o addopts=""
```

## Architecture

One control loop serves both environments:

```
capture -> perceive -> decide -> execute -> verify -> recover
```

`AgentLoop` (`src/operon/agent/loop.py`, ~3000 lines) is the orchestrator. Each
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
  coordinate-thrash pause, max steps, word-only stop, secret-type gate, visual servo) are not part of the harness and stay.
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

Mistakes caught in review, by Codex, or by a failed run, one line each. A PR that fixes such a mistake adds
its lesson here, or, if code can check it, a guard in `tests/test_invariants.py`. Lines marked [guarded: ...] name that
guard; [drift check: ...] names a test that only catches honest drift.

- Linux TYPE pasted with ctrl+v and terminals ignored it -> type short printable ASCII key by key; paste only what has no key (KAN-166, #280).
- Scroll amounts are pixels but pyautogui takes wheel clicks, so pages jumped hundreds of notches -> convert with `wheel_clicks()` in `executor/scroll_units.py` (KAN-171, #346) [guarded: `test_scroll_goes_through_wheel_clicks`].
- NAVIGATE and `start_url` accepted `file:` and other schemes -> every path that opens a URL checks `is_web_url()` first (KAN-191, #359) [guarded for `.goto()`: `test_goto_is_guarded_by_is_web_url`].
- `run_shell` inherited API keys from the environment -> every process the model can start (shell, launched apps) gets `env=launch_env()` (KAN-181, #356) [guarded for `Popen`/`create_subprocess_*` in the executors and tool runner: `test_spawned_processes_use_launch_env`].
- A denylist of secret-looking names let a key named GH_PAT through to shells and launched apps -> launch_env passes only a short allowlist of known-safe names, so an odd name is hidden (KAN-187) [guarded: tests/core/test_launch_env.py].
- `http_get` could reach private addresses through DNS, redirects, the env proxy and IPv4-mapped IPv6 -> check every resolved IP, `trust_env=False`, `follow_redirects=False` (KAN-181, #356) [client flags guarded: `test_tool_http_client_is_locked_down`].
- The API key was printed, and serve and CORS were open -> never print a key, bind to loopback, refuse `CORS_ORIGINS=*` (KAN-180, #352).
- A key file was readable by other users, and the fix missed files that already existed -> create secret files owner-only and tighten existing ones on update (#336).
- Model clients gave up on 429 and 5xx, and a failed turn stayed in the conversation -> honor `Retry-After`, back off, roll the failed turn back (KAN-173, #348).
- Browser confirm dialogs skipped the trust gate -> a dialog is an action: gate it, and bind the approval to that one dialog (KAN-172, #350).
- Run-cost readers counted a step with no usage file as $0 -> report missing usage as a gap; readers of run files accept null fields (KAN-177, #358).
- A new pre-execution skip ignored a person's gate approval, which the gate stage had already used up -> any check that can stop an action reads the approval the gate stage captured (KAN-207, #381).
- A fresh-look screenshot was awaited after the gate stage's cancel check, so a stop could still let the click run -> any await added between the gate's cancel check and execution rechecks `_run_cancelled` after it (KAN-207, #381).
- A timing test had no margin and failed by 0.03 s on CI -> size test delays at several times the worst measured sample, and note the measurement next to the constant (KAN-211, #364).
- A workflow checkout kept its token in `.git/config` -> `persist-credentials: false` on every `actions/checkout`; run zizmor before pushing workflow edits (#351).
- A test that shells out to bash failed on Windows, where bash may be WSL with no distro -> skip such tests on Windows; offline checks must pass there too (KAN-195, #360).
- A stop step's run.jsonl row named an after screenshot that was never written -> `after_artifact_path` and `executed_action.artifact_path` name only a screenshot the executor actually took; null otherwise (KAN-218, #368; KAN-219).
- `/bench` PR comments run `main`'s copy of the workflow file, not the PR's -> a workflow change takes effect for `/bench` only after merge (found during the #191 restructure).
- The PR-gate label job runs main's copy of `scripts/pr_gate.py`, so a new flag failed the check -> pass new flags only when the base script supports them, until merged (#374).
- A settle frame grab could launch the browser inside the wait's time limit, where a slow start is cancelled half-way -> a frame grab only reads a session that already exists; it never opens one (KAN-203, #380).
- A changed default (no Win+D on your own PC) silently took the clean screen from the live desktop benchmarks -> when a default changes, find every caller that relied on the old one and make it ask explicitly (KAN-205, #379).
- A Google workload identity mapping read an OIDC claim (`job_workflow_ref`) that a directly started run may not carry -> map an optional claim as `"claim" in assertion ? assertion.claim : <fallback>`, and check a direct start and a called run both sign in at apply (KAN-224, #386).
- The pipeline skill was named here but never committed, so cloud story threads planned and coded everything in one Opus session (PRs 369-386) -> the skill lives in `.claude/skills/pipeline/` and every PR body records who did each step (#387, 2026-11-27).
- The verifier PASS was a comment the coding account could post itself -> the gate trusts only check runs from the operon-verifier GitHub App (slug and App ID), whose key only the verifier session holds (KAN-260, revived from #388).
- A reusable workflow's job with `environment:` got an empty key because the caller didn't pass it -> callers pass environment secrets by name (never `secrets: inherit`) (KAN-282, #391) [guarded: `test_every_caller_of_a_paid_workflow_passes_the_gemini_key`, `test_no_caller_inherits_secrets`].
- PRs 389 and 390 merged with only unit tests and reviews behind them -> every gate-merged PR needs a "Real check:" line with a real $0 run link (since #436, a successful run or job of the head; see the #436 line below); the gate refuses without it (KAN-298, #393) [guarded: `tests/ci/test_pr_gate.py::test_merge_needs_a_real_check_line`].
- PRs 389 and 390 merged still saying "Review: Fable 5.2 (pending)" -> update the "Who did what" line as each stage passes, before each marker; the gate refuses a line that still says pending, in progress, running, TBD or another placeholder (KAN-300, #399; widened in KAN-309) [guarded: `tests/ci/test_pr_gate.py::test_merge_refuses_a_pending_who_did_what_line`].
- The gate treated any link as a Real check, so #389 and #390 auto-merged with no run and a pending Fable line and #434, #431 and #429 cited a commit or a replay of an older SHA -> the gate requires a successful workflow run or job of the head (a link to a job of a cancelled run is judged by that job, a bare cancelled run is refused; a comment counts only when it embeds one), keeps verifier, Codex and Fable passes on that head, refuses mergeable_state dirty, and fails closed when the proof or the mergeable state cannot be read (#436) [guarded: `tests/ci/test_pr_gate.py::test_a_commit_url_is_not_a_real_check_of_the_head`, `test_dirty_blocks_low_risk_and_risky`].
- A job URL with a log fragment (`#step:3:1`), or a job from an earlier attempt of the same run, was rejected even when that job succeeded on the head -> strip the query and fragment before matching a run or job URL (keep `#issuecomment`), and fetch a linked job by its id, checking the job's own `run_id` (#436) [guarded: `tests/ci/test_pr_gate.py::test_a_job_log_fragment_is_still_that_job`, `test_a_job_from_an_earlier_attempt_still_counts`].
- A text check of workflow YAML kept missing tricks (escapes, tags, fake block headers, flow mappings) over four review rounds -> every workflow file except the four non-paid ones waits for Vickey; never approve workflow edits by scanning their text (#402) [guarded: `tests/ci/test_pr_gate.py::test_every_workflow_edit_waits_whatever_its_text_except_free_workflow_edits`].
- A scan of code that merges without Vickey was treated as a security check over several review rounds -> keep such tests as drift checks; gate only on what starts a paid run or sets its cost or model (#402) [drift check: `tests/ci/test_pr_gate.py::test_no_free_eval_module_is_imported_by_a_paid_entry_point`].
- A new report type (OSWorld) was imported without what the dashboard's readers need (Evals filter, own cell per experiment arm, partial flag, outcome counters), found by Codex -> when a new run type is imported, check every reader of `bench_runs`: Evals filter, Leaderboard grouping, flags, outcome chart (KAN-287, #401).
- The OSWorld executor's failed batch had no `batch_failed_index`, so Claude was told calls that had already run were skipped and could repeat them -> every executor that runs a BATCH sets `batch_failed_index` on a failed or stopped child, like `DesktopExecutor` (KAN-291, #404).
- `jit-runner.sh` read only the first 100 runners -> the list calls that decide what to delete read every page and stop on a failed page or the page cap, and `wait_online` treats a failed listing as "not yet" for that poll (KAN-289, #403) [guarded: `tests/ci/test_bench_runners.py::test_cleanup_and_start_read_every_page_of_runners`, `test_cleanup_fails_when_the_runner_list_fails`].
- A function run inside `$(...)` loses `set -e`, so a failed API call was silently skipped (this PR's first paging version had it; review caught it) -> in bash, check each call's status inside functions used in command substitution (`|| return 1`) (KAN-289, #403) [guarded: `tests/ci/test_bench_runners.py::test_cleanup_fails_when_the_runner_list_fails`].
- The runner-token check proved only that the token was set and could list, so a read-only token failed after the VM was up -> before anything that bills, prove the exact permission the later step needs (cleanup asks for a registration token) (KAN-289, #403) [guarded: `tests/ci/test_bench_runners.py::test_cleanup_fails_when_the_token_cannot_register_runners`].
- Claude's held-key `text` on a click or scroll was dropped, so a shift-click ran as a plain click and the selection went silently wrong -> map every field of a model's call to an action field or fail the step loudly, never drop one silently; a held key is part of what a person approves (KAN-292, #405).
- A held key stayed down when pyautogui's fail-safe stopped keyUp -> release held keys and the mouse button through pyautogui's undecorated function (`__wrapped__`), never by writing the process-wide FAILSAFE flag, and never let a key-up path raise past the rest (KAN-292, #405).
- Held keys on a click let alt+F4 past the hotkey block -> only shift, ctrl, alt or the OS key may be held; any key path the model controls goes through the same safety checks as a hotkey (KAN-292, #405).
- The OSWorld servo refused typing and clicks into empty fields, so Calc ecb0df7a saved an empty list -> the OSWorld servo refuses only a click target that was not the same blank in the model's screenshot, and never gates typing, like DesktopExecutor (KAN-293, #407).
- A launch wait that polled a remote screenshot checked its deadline only between polls, so a hanging grab could stretch 10 s to 25 s (found by Codex) -> bound every await inside a time-limited wait by the time left (KAN-294, #408) [drift check: `test_launch_wait_is_bounded_when_the_screenshot_endpoint_hangs`, `test_launch_before_grab_is_bounded_too`].
- Dependabot bumped CodeQL's init and analyze in separate PRs (#410, #411) and each failed CodeQL on a version mismatch -> group all action bumps into one Dependabot PR, and every `github/codeql-action` step pins the same ref (#413) [guarded: `test_codeql_action_steps_share_one_version`, `test_dependabot_groups_every_action_bump_into_one_pr`].
- A review note quoted a Dependabot limit (no fix that needs a newer parent) that GitHub states only for other ecosystems, and a comment repeated it for npm -> read the per-ecosystem sentence in GitHub's docs before putting a docs claim in a comment (#416).
- The alt+F4 block compared the text "alt+f4", so `altleft+f4`, `f4+alt` or `ctrl+alt+f4` closed the focused app -> a safety block on keys compares canonical key names (`chord_names`, which `blocked_chord` uses), in any order and with extra keys, never the raw text (KAN-315, #419) [guarded: `tests/core/test_held_keys.py::test_hotkey_chords_are_not_compared_as_raw_text`].
- `infra/` (KAN-224) was added without being put on the gate's needs-vickey list, so a later infra-only PR could have merged without Vickey although it sets what the paid VM costs and may reach (a KAN-224 verifier note, see KAN-279) -> when a new folder holds code that decides paid-run cost or access, add it to the gate's needs-vickey list in the same PR (KAN-279, #420) [guarded for `infra/`: `tests/ci/test_pr_gate.py::test_kan_279_terraform_infra_waits_for_vickey`].
- The gate's path lists grew one tuple entry per patch (#402, #420, #429) -> a path rule is a `ClassRule` row and the lists are that table filtered by kind; a hand-written tuple is refused [guarded: `tests/ci/test_gate_rules.py::test_path_lists_are_rows_not_hand_written_tuples`].
- A longer `needs-vickey` label description (KAN-279's first try) hit GitHub's 100-character limit and failed the PR gate's "Label PR" job with HTTP 422 -> keep every `gh label create` or `gh label edit` description at 100 characters or fewer (#420) [guarded: `tests/ci/test_pr_gate.py::test_workflow_label_descriptions_fit_githubs_limit`, proved to fire by `test_label_description_check_refuses_what_it_cannot_measure`].
- A takeover cancelled a paused run's approval but kept its question, so after a restart the page asked "Approve opening the start page?" and a yes did nothing -> `AgentState.cancel_ask()` drops the question with the approval, and it is the only builder of a stripped `PendingApproval`; a function that sets `in_takeover = True` has to call it (KAN-236, #421) [guarded: `tests/agent/test_waiting_moment.py::test_taking_over_cancels_the_ask`].
- After a click the browser took the newest tab in the list and the popup listener adopted background tabs, so a ctrl-click's tab hijacked later clicks (Codex, #405) -> follow only a page this action opened, wait briefly for it after a held-key click (Chromium adds it late with no popup event), and every path that moves the run's page honours the background-tab check (KAN-314, #426) [drift check: `tests/executor/test_browser_native_new_tabs.py::test_a_plain_click_never_takes_an_older_background_tab`, `tests/browser_e2e/test_held_key_tabs.py`].
- The OSWorld secret error still named the clipboard after KAN-290 removed it, and typing a long special-character text in one command outlasted OSWorld's 120 s limit -> when a mechanism changes, update every message that names it, and keep each remote command's estimated time under a budget well inside the server's limit (KAN-301, #425).
- A decline, a live-view correction and a hand back queued their note (and a hand back flipped `in_takeover`) before the resume, so a refused resume left that note for the wrong state -> queue the note with `attempt_while_waiting()`, which puts the note and the fields back when the run is still waiting; `set_override_hint` is not called from anywhere else (KAN-308, #428) [guarded: `tests/agent/test_waiting_moment.py::test_a_refused_resume_puts_the_note_and_the_takeover_back`].
- The replay check compared a fixed list of action fields and missed the held keys added in KAN-292, so a shift-click turning into a plain click replayed as "the same" -> every `AgentAction` field is compared by `evals/replay.py` or named there as not compared (KAN-313, #427) [guarded: `tests/evals/test_replay.py::test_every_action_field_is_compared_or_named_as_not_compared`].
- KAN-206 labelled an unchecked done "Model says done" in `operon run` and the front door, but the observer view still showed a plain success (found by Fable 5.2 in #377) -> when a run's outcome label changes, update every view of a run (the front door's list and report, the observer) through the one helper, `outcome_label` (KAN-237, #422) [drift check: `tests/api/test_observer.py::test_observer_labels_an_unchecked_done_like_operon_run`].
- Vercel's free plan hit 100 deploys a day and failed its commit status on PRs that change no dashboard file, so the gate refused them for a day (PRs 424 and 426) -> the gate leaves out the `Vercel` status when no changed file can affect the dashboard build, failing closed (KAN-320, #430) [guarded: `tests/ci/test_pr_gate.py::test_a_failed_vercel_status_still_blocks_a_dashboard_pr`] [drift check: `tests/ci/test_pr_gate.py::test_the_dashboard_build_reads_nothing_outside_its_folder`].
- A new stop reason (`model_only_talked`, KAN-204) was added without its entry in the two stop-reason -> cause tables, so a run file with no saved cause read "other" (found by Fable 5.2 on #378) -> when a stop reason that can end a failed run is added, add it to `src/operon/agent/failure_cause.py` and `evals/failure_cause.py` (KAN-253, #423) [guarded only for a stop reason whose value is also a failure cause: `tests/agent/test_failure_cause.py::test_every_cause_that_is_also_a_stop_reason_derives_to_itself`; the two tables matching: `tests/evals/test_failure_cause.py::test_the_bench_cause_table_matches_operons_own`].
- Only the nightly run opened the `nightly-failure` issue, so a red run after a merge (2026-12-01, 09:31Z to 13:28Z) told nobody -> every ci.yml run on main reports (schedule, the gate's post-merge run, push), and only for main's current head, one report at a time per commit so two runs cannot open two issues (KAN-304, #431) [guarded: `tests/ci/test_nightly_ci.py::test_every_run_on_main_reports_not_only_the_nightly`, `::test_run_on_an_older_commit_leaves_the_issue_alone`, `::test_manual_run_on_another_branch_cannot_cancel_mains_post_merge_run`, `::test_reports_run_one_at_a_time_so_two_cannot_open_two_issues`].
- A skipped action wrote its trace and hint before the stop check -> record a skip only after the cancel recheck (KAN-266, #424) [drift check: `test_a_stop_during_the_look_writes_no_trace_hint_or_no_progress_update`].
- Reading an approval to check it deleted it when the model moved on -> a read-only check never consumes or drops an approval (KAN-266, #424) [drift check: `test_flag_on_the_gate_stage_leaves_a_stored_approval_alone`].
- The fresh look's extra screenshot inherited the 120 s guest timeout (30 s in the browser), holding a click that long -> every extra I/O call before an action gets its own short bound (KAN-266, #424) [drift check: `tests/environments/test_guest_remote.py::test_peek_uses_its_own_short_timeout_not_the_shared_one`, `tests/environments/test_osworld.py::test_peek_uses_its_own_short_timeout_not_the_shared_one`, `test_peek_timeout_raises_guest_unavailable`, `test_peek_frame_screenshot_has_a_short_timeout`, `test_peek_frame_screenshot_is_bounded_too`].
- A dialog approval kept after a skipped click was armed for whatever action came next -> the whole action is the key to a kept approval (every field, every batch child, a drag's end point), and a pause and resume must not re-arm it (KAN-266, #424) [drift check: `test_a_kept_approval_is_dropped_when_only_a_later_batch_child_moves`, `test_resume_does_not_rearm_an_approval_kept_after_a_skip`].
- Cancelling an await on a thread (`asyncio.to_thread`) does not stop the thread, so a late screenshot leaked -> don't cancel thread-backed I/O; clean up its late result, and keep per-call state local, not on a shared flag (KAN-266, #424) [drift check: `test_a_peek_that_finishes_after_the_bound_leaves_no_file`, `test_a_late_peek_cannot_stop_a_real_capture_recording_focus`].
- A new free exception (docs under evals/, infra/, scripts/) let a nested `.claude/` file through as risky (found by Codex) -> every new exception in the gate first excludes dot folders and `is_claude_gated` paths (KAN-319, #429) [guarded: `test_classify` rows for `scripts/.claude/...`].
- Local actionlint had no shellcheck, so the new Workflow lint passed locally and failed on CI -> pin shellcheck in the command and pass `-shellcheck` explicitly (KAN-319, #429) [guarded: `test_workflow_lint_is_a_required_check_and_runs_on_every_pr`].
- A changed test module that only failed to import on the base code counted as proof that the test fails without the fix -> an import or collection error alone is never proof; re-run that module on the PR's own code and count it only if a test passes there (KAN-284, #433) [guarded: `tests/ci/test_red_test_check.py::test_import_only_on_base_but_test_fails_on_head_is_not_red`].
- The first head check ran in whatever checkout was current instead of the requested `--head` revision (found by Codex) -> a check that verifies a revision must run that revision in a git worktree at it, never the working tree (KAN-284, #433) [guarded: `tests/ci/test_red_test_check.py::test_import_only_uses_requested_head_not_checkout`].
- Review caught a cleanup warning printed twice, a warning saying the worktree could not be removed when the fallback removed it, and "it failed" for a module that ran no test -> a message states what happened, once and accurately (KAN-284 follow-up, #438) [guarded: `tests/ci/test_red_test_check.py::test_worktree_remove_failure_keeps_verdict`, `tests/ci/test_red_test_check.py::test_import_only_on_base_but_head_collects_no_test_is_not_red`].
- OSWorld TYPE cleared with Ctrl+A then Delete, emptying an entire Calc sheet outside cell edit mode -> select with Ctrl+A and let typing replace the selection, as DesktopExecutor does; Backspace opens a Calc dialog (KAN-323, #441) [guarded: `tests/environments/test_osworld.py::test_type_clicks_clears_and_enters`] [drift check: `tests/desktop_e2e/test_osworld_calc_clear.py`].
- A Claude click or scroll with no position went to the screen centre, and the first fix saved the pointer before the action ran -> remember the last spot the pointer reached and commit it only for calls that ran (KAN-325, #440) [drift check: `tests/agent/backends/test_browser_claude_computer_use.py::test_pointer_tracks_only_executed_calls`].
- OSWorld lacked the desktop alt+F4 and unknown-key checks, and desktop key aliases diverged -> OSWorld and the Windows/Linux desktop executors share key translation, hotkey blocking and unknown-key helpers (KAN-315, KAN-324, #443) [guarded: `tests/environments/test_osworld.py::test_kan_324_blocked_chord_never_reaches_vm`, `tests/environments/test_osworld.py::test_kan_324_unknown_key_refused_on_host`].
- Shared normalization dropped literal plus and whitespace keys and remapped print, and live takeover split chords separately -> preserve literal plus (including spaced forms), native whitespace and print, share chord parsing and refusal wording, normalize spaced names case-insensitively, and reject empty chord parts (KAN-324, #443) [guarded: `tests/api/test_frontdoor.py::test_takeover_input_rejects_empty_chord_parts`, `tests/agent/backends/model_adapter/test_actions.py::test_key_translation_retains_punctuation`, `tests/agent/backends/model_adapter/test_actions.py::test_key_translation_retains_literal_plus_in_key_list`].
- Browser punctuation aliases were not valid Playwright names -> map browser aliases to Playwright names and compact spaced names against the browser's own key names (KAN-324, #443) [guarded: `tests/executor/test_browser_native_audit_fixes.py::test_punctuation_alias_is_a_playwright_key`, `tests/executor/test_browser_native_audit_fixes.py::test_key_reaches_playwright_normalized`].
- The VM advertised unmapped keys -> check the actual VM keyboard mapping before pressing, including keycode 0 on X11 only; the desktop map still overrides differing names (desktop "escape", OSWorld "esc") (KAN-324, #443) [guarded: `tests/environments/test_osworld.py::test_vm_keyboard_mapping_refuses_unmapped_keys`] [drift check: `tests/test_invariants.py::test_known_keys_match_installed_pyautogui`].
- A test string passed as `key="..."` matched gitleaks' generic-api-key rule and failed the Secrets check on every commit that held it -> put such test values in a variable, and keep one test that pins the exact error wording; fix it before the first push, since the scan reads every commit of the PR (KAN-324, #443) [drift check: `tests/executor/test_desktop.py::test_key_refusal_message_templates`].
- Raw browser chords bypassed the shared splitter, and the Playwright alias test silently passed without a driver layout -> use `hotkey_keys` for browser chords while retaining Playwright spellings, and fail the test if the installed keyboard layout cannot be read (KAN-324, #443) [guarded: `tests/executor/test_browser_native_audit_fixes.py::test_key_reaches_playwright_normalized`, `pytest.fail` in `test_punctuation_alias_is_a_playwright_key`].
- Single spaced browser/Claude names and literal whitespace keys reached Playwright unchanged -> compact known names as for chords, map tab/newline/carriage return to Tab/Enter, and refuse browser function keys above F12 before pressing (KAN-324, #443) [guarded: `test_single_key_normalizes_known_names_only`, `test_key_names_map_to_playwright`, `test_key_accepts_lone_whitespace`, `test_unsupported_browser_function_key_refused_before_press`].
- OSWorld drag pressed and released with no pauses and `\r\n` typed two Enters -> match the Windows drag sequence and fold `\r\n` to `\n` before typing (KAN-327, #447).
- Browser lock, print-screen and xdotool side-key names were missing from the Playwright table, so Num Lock, Print and Super_L failed inside Playwright with "Unknown key", and f0/F013 missed the F13 check and failed there too -> map those names in the browser table and in Claude's key translation (Playwright spelling, so "caps lock" is CapsLock), and refuse every f+digits outside F1–F12 with the browser's own message before press (KAN-329) [guarded: `tests/executor/test_browser_lock_print_keys.py`, `tests/agent/backends/test_claude_lock_print_keys.py`].
- Claude's shared key table mapped Menu and apps to Playwright's ContextMenu, which desktop and OSWorld then refused as an unknown key -> fold ContextMenu back to apps in the shared key aliases, the same way Control folds to ctrl (KAN-329) [guarded: `tests/executor/test_context_menu_key.py`].
- pyautogui typed "<" as ">" on X11 layouts with a less/greater key (it presses Shift plus that key) -> type "<" with a remapped keycode on both Linux executors, as for accents (KAN-326, #453) [guarded: `tests/executor/test_linux_desktop.py::test_less_than_is_typed_with_xtest`, `tests/environments/test_osworld.py::test_less_than_uses_xtest_in_ascii_text`] [drift check: `tests/desktop_e2e/test_input_regressions.py::test_less_than_arrives_intact_on_linux_desktop`].
- Channel counts (KAN-274) counted a hand-over step as nothing, a nested batch as one pixel action, and a batch's unrun children as run -> count a hand-over once as `other`, flatten a batch to its leaves, and count a tool call from its `tool_outputs` (what was attempted), not from the planned action tree, and an action the fresh look skipped (`STALE_TARGET_BEFORE_ACTION`) counts as nothing (KAN-274, #466) [guarded: `tests/agent/test_channels.py::test_nested_batch_counts_its_leaves_not_the_inner_batch`, `::test_a_failed_inner_batch_does_not_count_tools_that_never_ran`, `::test_an_action_the_fresh_look_skipped_is_not_counted`, `tests/agent/test_approval_and_stop_safety.py::test_a_handover_the_model_chose_counts_as_other`].
- A pull_request_target workflow in this public repo ends in startup_failure on every run (GitHub blocks that trigger without an Actions policy) -> do not add pull_request_target.
- A Codex review request was deduped by the committer date when GitHub returned no push time, so a review of an older head covered a later push of an earlier commit (Codex on #461) -> tag the requested head SHA in the comment and skip only a request for that SHA, or a request posted after a real push timestamp; never treat the committer date as the push time.
- A synthetic action built for a gate lost the full label and the person's approval, and risk categories judge only pointer-like actions -> gate a new action type through every rule (categories, deny/confirm on typed text and chosen option): keep the full label, judge typed values and options by the operator's phrases, never display them (KAN-270, #468) [guarded: `tests/agent/structure/test_runner.py::test_control_action_keeps_the_full_label_for_the_gates`, `tests/agent/test_structure_loop.py::test_a_deny_phrase_in_typed_text_pauses_at_the_gate_stage_without_showing_the_text`, `tests/agent/test_structure_loop.py::test_a_select_is_judged_by_the_option_it_picks`].
- A multi-item call that failed midway hid earlier items, and the secret was scrubbed after the note was shortened -> report earlier items, and scrub secrets from the ORIGINAL text before shortening it (KAN-270, #468) [guarded: `tests/agent/structure/test_runner.py::test_an_exception_on_one_item_keeps_earlier_lines_and_hides_the_typed_value`, `tests/agent/structure/test_runner.py::test_a_multiline_or_long_typed_value_never_survives_scrubbing`].
- In ask mode the approval named only the call, and a call that opened no pause ran controls the person never saw -> the approval names what runs (all controls), and the typed values and options are part of the approved fingerprint as a digest (KAN-270, #468) [guarded: `tests/agent/test_structure_loop.py::test_ask_mode_approval_names_the_control`, `tests/agent/test_structure_loop.py::test_ask_mode_blocks_a_control_the_approval_never_showed`, `tests/agent/test_structure_loop.py::test_an_approval_for_one_typed_value_does_not_cover_a_re_decided_other_value`].
- Per-call state sat on a shared executor field, and a missing gate let a control run -> the gate-side lookup of a call's controls takes the run id explicitly (the executor's shared `_run_id` is still passed to the tool runner), and a missing gate fails closed (KAN-270, #468) [guarded: `tests/executor/test_tools_structure.py::test_a_control_is_refused_when_no_check_is_installed`, `::test_the_controls_of_a_call_come_from_the_run_it_is_gated_for`].
- The browser structure backend cut long control names, numbered look-alike controls by place, let a select take an option by hidden value and ignored a cancelled page dialog, restarted its element numbers on a reload, clicked a button for a `type` call and let a tooltip, aria-label, aria-labelledby or label element hide the words on a control (Codex, KAN-271, #465) -> a backend keeps the full name for the gates, names a control by the element itself, accepts only the visible option label the gates judged, and reports a pending dialog as a stop, tags handles and the window with a per-document id, refuses `type` on a non-editable control, and shows the control's own words beside any label [drift check: `tests/executor/test_browser_structure.py::test_a_reload_with_the_same_url_and_title_invalidates_old_handles`, `::test_type_into_a_button_is_refused_and_clicks_nothing`, `::test_visible_text_is_not_hidden_by_a_tooltip_or_a_label`, `::test_a_referenced_label_does_not_hide_the_visible_words`,  `tests/executor/test_browser_structure.py::test_a_removed_duplicate_does_not_hand_its_handle_to_the_next_one`, `::test_a_select_only_takes_an_option_label_never_its_hidden_value`, `::test_a_long_name_is_kept_whole_for_the_gates`, `::test_a_dialog_the_click_raises_stops_the_sequence`].
- A dialog that stopped an `act_on_controls` call after some of its controls ran was approved, and the whole call replayed, so the first control could run twice (Codex, KAN-271, #465) -> an approved dialog never replays a held `act_on_controls` call; the model reads the controls again and repeats only what is still needed [drift check: `tests/agent/test_loop_page_dialogs.py::test_a_dialog_stopped_act_on_controls_call_is_never_replayed`].
- An accessibility handle was the control's place in the tree, so after a row went an identical "Delete" took its place; the helper also had a mouse-click fallback that skipped the click gate, and a cancelled call left the helper running -> a handle is the object's own id (bus name + object path), never its position; every click goes through the desktop click gate; kill a helper process when its await is cancelled (KAN-272, #467) [guarded: `tests/executor/test_atspi_backend.py::test_a_handle_follows_its_control_when_rows_move_or_go`, `test_the_helper_never_clicks_with_the_mouse`, `test_a_cancelled_call_kills_the_helper`].
- A Codex findings review whose commit sha differed only by letter case did not block a clean backup review -> compare that sha with `_sha_is`, the same case-insensitive compare a carried review uses (KAN-337).
- A backup review downloaded the pull request's live diff after it had recorded the head sha, so a push in that gap could stamp the clean diff on the other sha -> download the compare diff of that exact sha, and post only when the head is still that sha (KAN-337).
- An in-progress Codex review held the gate forever, so a clean backup review of that head could not unblock it -> only a completed Codex review of this head holds; an unfinished one leaves room for the backup (KAN-337).
- A backup marker was treated as a finished review even when its workflow run failed, so the head was never retried -> a marker counts only when that run completed with success (KAN-337).
- The backup scan stopped after the first 20 open pull requests, so a later one with a silent Codex was never reviewed -> read every page of open pull requests (KAN-337).
- A successful backup run still counted after its verdict artifact expired at 14 days, so the gate rejected the review and the scan never retried it -> a marker counts only while that run succeeded and the backup-review artifact is still listed (KAN-337, Codex on #472).
- The gate kept only the newest backup marker, so a later failed run hid an earlier successful review of the same head, and a shared head SHA took the first artifact row whatever pull request it was for -> try markers newest first and keep the first one that validates, and match the verdict on the pull request number as well as the SHA (KAN-337, Codex on #472).
- A backup of a pull request that targeted a feature branch was reused after it was retargeted at main with the same head, so changes that lived only on that branch were never scanned -> collect a backup only for a pull request that targets main, and accept a verdict only when its recorded base is main (KAN-337, Codex on #472).
- A later Codex summary for an older commit hid a completed findings review of the current head, so a clean backup could merge it -> when deciding whether the backup may stand in, use the newest Codex review of this head (KAN-337, Codex on #472).
- A later in-progress Codex summary of the same head erased a completed findings review, so a clean backup could merge before the re-review finished -> the newest completed review of this head still holds while a re-review is pending (KAN-337, Codex on #472).
- The gate treated mergeable_state behind as ready, but the ruleset that requires the branch to be up to date refused the merge -> behind is not ready; the sweep calls GitHub's update-branch API with the expected head SHA and leaves one note per head [guarded: `tests/ci/test_pr_gate.py::test_a_branch_behind_main_is_not_ready`].
- A branch update made with the workflow GITHUB_TOKEN does not start pull_request checks -> after the new head appears, a separate job with actions: write dispatches ci.yml, security.yml, and red-test.yml; the dispatch ref is the branch name, because a commit SHA is not a workflow dispatch ref, and the security dispatch passes the base and head so gitleaks scans the pull range [guarded: `tests/ci/test_pr_gate.py::test_an_updated_branch_dispatches_the_free_checks`].
- Clearing head_sha for every current paid workflow name would drop the commit on a standalone grounding or OSWorld import -> only `Run Operon on test tasks (paid)` clears it [guarded: `tests/ci/test_pr_gate.py::test_dashboard_import_names_current_paid_workflows`] (OSWorld now takes its report's own commit, KAN-306).
- A pause after update-branch dropped the dispatch, a workflow_dispatch run never started the sweep, and the red-test checkout followed the movable pull ref -> record the dispatch before the pause exit, let a workflow_dispatch whose head branch is not main start the sweep, and check out GITHUB_SHA on a pull_request red test [guarded: `tests/ci/test_pr_gate.py::test_sweep_records_a_new_head_sha_before_the_behind_note`, `tests/ci/test_pr_gate.py::test_sweep_if_allows_only_pr_ci_and_trusted_pass_markers`, `tests/ci/test_pr_gate.py::test_red_test_workflow_dispatch_keeps_the_job_unconditional`].
- The Codex carry compared the raw ``main...sha`` diff, so a merge of main that only shifted hunk headers and context in a file the PR also touched (CLAUDE.md ``@@ -246`` to ``@@ -255``, translation.py ``@@ -333`` to ``@@ -336`` on #456) was reported as "Codex review is for another commit" -> compare each file's path and its ordered added and removed lines; still count mode, rename or copy paths, a missing newline and a binary file's own index line (KAN-338) [guarded: `tests/ci/test_pr_gate.py::test_codex_review_carries_when_main_shifts_hunks_in_a_touched_file`, `tests/ci/test_pr_gate.py::test_codex_review_does_not_carry_when_the_prs_own_lines_change`].
- Dropping hunk headers made a later commit that moved the same replacement to another place in the file look unchanged, so the old review carried (Codex on #473) -> a commit that is not a merge of main has to match the full diff, and a merge of main must not add or remove a line the reviewed diff already changed (KAN-338) [guarded: `tests/ci/test_pr_gate.py::test_codex_review_does_not_carry_when_the_same_edit_moves_inside_the_file`].
- The merge retouch check ignored which file a line belonged to, so main editing another file with the same text, including a blank line, blocked a carry whose three-dot diff had not changed (Codex on #473) -> pair each added or removed line with its path, and put that path on each GitHub commit patch (KAN-338) [guarded: `tests/ci/test_pr_gate.py::test_a_merge_of_main_carries_when_another_file_repeats_the_same_lines`].
- Git quotes a path such as café.py with octal escapes, and the retouch check compared that text to the real name, so a merge could carry a review over a change in that file; an empty commit after a shifted hunk was judged as a new edit (Codex on #473) -> decode quoted diff paths before the check, and an empty commit keeps the carry (KAN-338) [guarded: `tests/ci/test_pr_gate.py::test_a_quoted_path_retouch_does_not_carry`, `tests/ci/test_pr_gate.py::test_an_empty_commit_after_a_shifted_hunk_still_carries`].
- An unquoted path with a space was split at the first space, so the file's changes were ignored and a merge carried; a merge that was not main was refused on the API path even when the full diff was unchanged (Codex on #473) -> parse ``a/<path> b/<path>`` including spaces and fail closed when the path cannot be read, and compare any other merge with the full diff (KAN-338) [guarded: `tests/ci/test_pr_gate.py::test_a_spaced_path_retouch_does_not_carry`, `tests/ci/test_pr_gate.py::test_an_unchanged_topic_merge_carries_on_the_api_path`].
- A changed line ``++ b/other`` is written ``+++ b/other`` inside a hunk, and the retouch check treated it as a new file header, so later lines in the real file were ignored (Codex on #473) -> read ``---`` and ``+++`` as headers only before a hunk (KAN-338) [guarded: `tests/ci/test_pr_gate.py::test_a_hunk_line_that_looks_like_a_file_header_stays_a_change`].
- An API filename containing a newline was pasted into a diff header, so the name could inject another path and hide a retouch (Codex on #473) -> git-quote the filename before building the header, and refuse the carry if that header does not round-trip (KAN-338) [guarded: `tests/ci/test_pr_gate.py::test_a_filename_with_a_newline_cannot_inject_another_path`].
- A merge that swapped two identical functions moved the reviewed True to False onto the other function, and the diff only renamed the defs, so the retouch check missed it (Codex on #473) -> keep the line immediately above each edit and the function name on the hunk header, and still drop the numeric hunk ranges and the other context lines (KAN-338) [guarded: `tests/ci/test_pr_gate.py::test_a_merge_that_moves_the_edit_under_another_function_does_not_carry`].
- Counting that function name once per hunk dropped a clean review when main inserted lines between two edits and Git split their one hunk into two, even though each edit stayed under the same function (Codex on #473) -> keep the function name once per run of added or removed lines, so splitting or joining hunks does not change the fingerprint (KAN-338) [guarded: `tests/ci/test_pr_gate.py::test_a_merge_that_splits_one_hunk_still_carries`].
- Python's URL parser reads `https://evil.com\@good.com/` as good.com while Chrome opens evil.com -> the allowlist, the password filler and http_get share one WHATWG host parser, and a site that cannot be read clearly is refused (KAN-209) [drift check: `tests/test_invariants.py::test_no_site_is_read_from_urllib_or_httpx_outside_core_urls`].
- A new agent file named `top-reviewer` made the gate read it as unsafe (agent names must be plain words, `\w+`, no hyphen), so the PR would have waited for Vickey -> name agents with letters, digits and underscores only, and run `scripts/pr_gate.py classify` with `--repo` and `--ref` before pushing a `.claude/` change (docs/local-playbook.md).
- `secret_endpoint_ok` read the host with the WHATWG parser, but the OSWorld and remote executors connect with HTTPX, which reads `http://localhost\@evil.example/` as evil.example (Codex, KAN-341, #501) -> a check that decides where a secret may go uses `transport_host()` in `core/urls.py`, which returns a host only when the WHATWG and HTTPX parses agree [guarded: `tests/core/test_secret_endpoint.py::test_a_url_the_two_parsers_read_differently_is_refused`].
- KAN-346 stopped saving a stand-in rationale but dropped the read-side filter, so a run saved before it showed a model profile name or "Task complete." as the model's words (Codex, KAN-346, #501) -> when a writer stops producing a value, every reader still hides it in runs saved before the change, through the one helper `shown_rationale` in `api/legacy_rationale.py` [guarded: `tests/api/test_frontdoor.py::test_a_run_saved_before_kan_346_reports_the_real_words_not_the_stand_in`, `tests/api/test_observer.py::test_observer_hides_a_stand_in_rationale_an_old_run_saved`].
- A dialog stop before a type, inside three nested batches, dropped the deeper stop indexes from the typed field, and the done check then counted the never-typed text and a later save (Codex, KAN-344, #501) -> the typed `inner_stopped_indexes` always keeps every deeper index; only the human text leaves out marks the child detail already holds [guarded: `tests/agent/test_done_proof.py::test_a_focus_click_dialog_three_batches_deep_counts_neither_the_type_nor_the_later_save`].
- A crashed desktop step left the run running with no saved cause, while the browser step marked it failed -> the desktop step route marks that crash failed and records why, including a validation error mid-step (KAN-189) [guarded: `tests/api/test_desktop_routes.py::test_a_crashing_desktop_step_marks_the_run_failed_and_saves_why`].
- The OSWorld structure backend listed the controls of a window behind the active one at the same pixels, and the active window was not part of the fingerprint, so a click could land in the covering window (Codex, KAN-273, #464) -> a control of an inactive frame or dialog whose centre lies inside the active window is left out, and the active window is part of the fingerprint [guarded: `tests/environments/test_osworld_structure.py::test_a_control_covered_by_the_active_window_is_not_listed`]
- An OSWorld `act_on_controls` type on a button clicked it first, so it pressed the button without the click's risk checks (Codex, KAN-273, #464) -> the OSWorld backend refuses type on anything but a text field, as the browser backend does [guarded: `tests/environments/test_osworld_structure.py::test_type_on_a_control_that_is_not_a_text_field_sends_nothing`]
- The OSWorld hybrid switch passed `OPERON_TOOLS=all` with a Claude or GPT `--model`, whose adapter declares no tools or structure, so a "hybrid" run would have measured vision-only under the hybrid label (verifier, KAN-276, #471) -> a run setting that only one model backend honours is refused for the others in the runner, the batch parser and the workflow [guarded: `tests/evals/test_osworld_model.py::test_hybrid_with_a_registry_model_is_refused_before_the_check_and_any_vm`, `tests/evals/test_bench_batch.py::test_hybrid_with_a_registry_model_is_refused`].
- The OSWorld hybrid switch turned the file tools on, but the file guard waits for a person on a path the task does not name and auto mode never answers it, so the first file call would have ended every hybrid task (Fable, KAN-276, #471) -> when a benchmark turns a tool on, prove with a $0 check that no gate it meets waits for a person (hybrid sets `OPERON_ALLOWED_FILE_ROOTS` to `/home`, `/tmp` and `~`) [guarded: `tests/evals/test_osworld_model.py::test_a_hybrid_run_lets_the_file_tools_reach_the_task_vms_files`].
- The OSWorld structure backend did not list editable AT-SPI `text` nodes, which GTK and LibreOffice use for many fields, so the model could not type into them (Codex, KAN-273, #464) -> an editable `text` node is a text field [guarded: `tests/environments/test_osworld_structure.py::test_an_editable_text_node_is_a_text_field_and_a_read_only_one_is_not`]
- An OSWorld `act_on_controls` type of about 1,000 characters outlasted the runner's 20 s act timeout, which cancels the wait but not the VM's command, so typing went on after the step was reported as timed out (Codex, KAN-273, #464) -> the OSWorld backend refuses text whose estimated typing time is over half the act timeout [guarded: `tests/environments/test_osworld_structure.py::test_type_text_longer_than_the_act_timeout_allows_sends_nothing`]
- A Claude refusal raised BackendCompatibilityError, so the run was labelled perception failed while a Gemini block was model blocked -> raise ModelBlockedError for the refusal, which the loop already labels model blocked (KAN-190).
- Opening the run list, one run, the usage page or a zip export, and desktop cleanup (`proc.wait`), ran on the API event loop, so the live view and the running task stalled while the dashboard worked -> those calls go through `asyncio.to_thread` and that await is not cancelled (KAN-192) [guarded: `tests/api/test_dashboard_event_loop.py`].
- The browser cleanup route said the browser was closed while the close was only scheduled, that close task was not kept, and a start that failed after launch left the browser running -> the route awaits aclose_run, the in-loop close task is kept until it finishes, and a failed start closes what it opened (an observable run closes only the new context and leaves the persistent browser) (KAN-193) [guarded: tests/executor/test_browser_native_close.py, tests/api/test_desktop_routes.py::test_browser_cleanup_waits_until_the_session_is_closed].
- The coordinate-thrash pause said the target failed 3 consecutive times, but the count is per point for the whole run and never resets -> the pause says how many times this run (KAN-194) [guarded: `tests/agent/test_kan194_leftovers.py::test_coordinate_thrash_pause_counts_the_run`].
- A step the thin harness did not check was labelled "rules", the full harness's critic fallback -> a step nobody checked is "none" (KAN-194) [guarded: `tests/api/test_frontdoor.py::test_a_step_the_critic_failed_on_is_not_shown_as_checked`].
- A done check split on the period inside a single-quoted `'hello.txt'`, so the typed text was no longer required and a period inside a quoted gap was read as the model's own admission (Codex, KAN-331) -> keep single-quoted spans whole when splitting a done message, the same way double quotes are kept, and do not treat an apostrophe in `didn't` as a quote [guarded: `tests/agent/test_done_proof.py::test_a_single_quoted_type_keeps_its_punctuation`].
- A single-quoted done closed at the apostrophe in `don't`, so the rest of the quote was read as the model's own gap (Codex, KAN-331) -> an apostrophe between two letters stays inside the quote, in the split and in the quote span [guarded: `tests/agent/test_done_proof.py::test_an_apostrophe_inside_single_quotes_stays_quoted`].
- A fresh look can skip a whole batch with no `batch_failed_index`, and the done check then treated every requested child as run (Codex, KAN-331) -> a `stale_target_before_action` result counts as nothing, the same way channel counts do [guarded: `tests/agent/test_done_proof.py::test_a_fresh_look_skip_of_a_batch_counts_no_child`].
- `I've typed` and `We've saved` were not claims, because the contraction was one word (Codex, KAN-331) -> `I've` and `We've` are first person, like `I` and `we` [guarded: `tests/agent/test_done_proof.py::test_a_contracted_subject_is_still_a_claim`].
- A curly apostrophe in typed text was straightened in the done message and left as-is in the log, so an exact type looked unlogged (Codex, KAN-331) -> compare the quote and the logged text after the same straightening [guarded: `tests/agent/test_done_proof.py::test_a_curly_apostrophe_in_typed_text_matches_the_log`].
- A coordinate type clicks its field and then types, and the done check only kept the type, so `I clicked the field and typed` looked unlogged (Codex, KAN-331) -> a successful type with a point also counts as that focus click [guarded: `tests/agent/test_done_proof.py::test_a_coordinate_type_counts_as_the_focus_click`].
- A desktop type that had already been entered was dropped when the later screenshot failed, because that error is also `Type failed:` (Codex, KAN-331) -> only the lowercase `type failed:` from the secret check, before any key is sent, is a refusal [guarded: `tests/agent/test_done_proof.py::test_a_type_that_failed_after_the_keys_were_sent_still_counts`].
- A browser type whose focus click opened a dialog returned success without sending the text, and the done check still counted the type (Codex, KAN-331) -> `Stopped before typing` keeps the focus click and not the text [guarded: `tests/agent/test_done_proof.py::test_a_dialog_on_the_focus_click_does_not_count_as_typing`].
- `I opened the website` required a click, so a navigate or a launched app looked unlogged (Codex, KAN-331) -> `opened` is satisfied by a click, a navigate, or a launch [guarded: `tests/agent/test_done_proof.py::test_opened_accepts_a_navigation_or_a_launch`].
- `I am not able to verify` and `I'm not able to open` were not gaps, because only `was not` counted (Codex, KAN-331) -> `am not` and `I'm not` are negations too [guarded: `tests/agent/test_done_proof.py::test_a_present_tense_inability_is_a_gap`].
- An OSWorld type that stopped between chunks was counted as the whole requested text, so an unsent suffix looked typed (Codex, KAN-331) -> `after typing at least N of M characters` keeps only the first N characters, including on an earlier attempt [guarded: `tests/agent/test_done_proof.py::test_a_type_stopped_between_chunks_keeps_only_the_sent_prefix`].
- An OSWorld type with CRLF line endings was sliced on the original text, so the confirmed prefix lost characters the VM had typed (Codex, KAN-331) -> the count applies after `\r\n` is folded to `\n`, for a standalone type and a batch type [guarded: `tests/agent/test_done_proof.py::test_an_osworld_prefix_counts_characters_after_crlf_is_folded`].
- `I have not only opened the file but also reviewed every page` was read as a gap, because `have not` was followed by `opened` (Codex, KAN-331) -> `not only … but also` affirms those verbs [guarded: `tests/agent/test_done_proof.py::test_not_only_but_also_is_not_an_admitted_gap`].
- `I have not only opened the file but also saved it` was marked OK with nothing in the log, because the claim check still treated `not only` as a denial (Codex, KAN-331) -> both verbs stay claims, and `I have not opened` stays a gap [guarded: `tests/agent/test_done_proof.py::test_not_only_but_also_still_checks_the_actions`].
- `I did not click but saved the file` was marked OK, because `not` reached `saved` across `but` (Codex, KAN-331) -> a claim negation stops at `but` or `and`, and the subject before it still counts [guarded: `tests/agent/test_done_proof.py::test_a_negation_stops_at_but_for_a_later_claim`].
- An OSWorld type with a secret that stopped between chunks was the whole requested text, because the detail has no character count (Codex, KAN-331) -> `after typing part of the text` keeps none of that text, so an unsent suffix is not typed [guarded: `tests/agent/test_done_proof.py::test_a_secret_type_stopped_between_chunks_does_not_keep_the_suffix`].
- A coordinate type that failed after the text was sent kept the typing and dropped the focus click (Codex, KAN-331) -> that click still counts, and a type refused before any input does not [guarded: `tests/agent/test_done_proof.py::test_a_type_that_failed_after_the_keys_were_sent_keeps_the_focus_click`].
- A finished type with `press_enter` sends Enter, and the done check kept only the text, so `I pressed Enter` looked unlogged (Codex, KAN-331) -> a successful type with `press_enter` counts as that Enter, and a type that stopped before Enter does not [guarded: `tests/agent/test_done_proof.py::test_a_finished_type_with_enter_counts_the_keypress`].
- A batch type that stopped between chunks was dropped with the failed child, so the sent prefix looked untyped (Codex, KAN-331) -> `after typing at least N of M characters` on a failed batch keeps that prefix of the stopping type, and not its Enter [guarded: `tests/agent/test_done_proof.py::test_a_failed_batch_type_keeps_only_the_sent_prefix`].
- A browser batch whose focus click opened a dialog before typing was counted as the full type (Codex, KAN-331) -> `Stopped before typing` inside the batch line keeps the focus click only [guarded: `tests/agent/test_done_proof.py::test_a_batch_type_a_dialog_stopped_keeps_only_the_focus_click`].
- A batch type whose Enter opened a dialog was dropped with that pre-type stop, because both say the page asked a question (Codex, KAN-331) -> the batch line keeps `Stopped before typing` only when the child stopped first, and a later dialog still counts the text and Enter [guarded: `tests/agent/test_done_proof.py::test_a_batch_type_a_dialog_stopped_keeps_only_the_focus_click`].
- `I did not change the title but saved the file` was a gap, because `did not` reached `saved` across `but` (Codex, KAN-331) -> a gap negation stops at `but` or `and` [guarded: `tests/agent/test_done_proof.py::test_a_negation_stops_before_but_or_and`].
- A `write_file` nested as a batch inside a batch was only a generic tool, so `I wrote "hello"` looked unlogged (Codex, KAN-331) -> tool outputs are paired with the tool leaves, including nested batches [guarded: `tests/agent/test_done_proof.py::test_a_nested_batch_keeps_the_tool_it_ran`].
- A click the visual servo refused before the pointer moved still counted as a click (Codex, KAN-331) -> a detail that starts `visual servo:` is a refusal, and a failure after the click still counts [guarded: `tests/agent/test_done_proof.py::test_a_visual_servo_refusal_is_not_a_click`].
- A click outside every monitor was refused before the pointer moved and still counted (Codex, KAN-331) -> `outside all monitor bounds` is a refusal, and a failure after the click still counts [guarded: `tests/agent/test_done_proof.py::test_a_click_outside_the_monitors_is_not_a_click`].
- A click, drag, or scroll refused because a non-modifier was held still counted (Codex, KAN-331) -> that held-key refusal is not evidence, and a failure after the pointer moved still counts [guarded: `tests/agent/test_done_proof.py::test_a_held_key_that_is_not_a_modifier_is_not_a_click`].
- A type that finished inside a nested batch was dropped when a later hotkey was blocked (Codex, KAN-331) -> `inner batch failed at N` keeps the children before that one, not the rejected action [guarded: `tests/agent/test_done_proof.py::test_a_type_before_a_blocked_hotkey_in_a_nested_batch_counts`].
- A type three batches deep was dropped when the hotkey after it was blocked, because only the outer failure index was used (Codex, KAN-331) -> each `inner batch failed at N` is applied at that level, and the rejected action is not kept [guarded: `tests/agent/test_done_proof.py::test_a_type_three_batches_deep_still_counts_when_a_later_hotkey_is_blocked`].
- `I saved the file without seeing any errors` was a gap, because `without` met `seeing` (Codex, KAN-331) -> seeing no errors or issues is not an admission that a check was skipped [guarded: `tests/agent/test_done_proof.py::test_seeing_no_errors_is_not_an_admitted_gap`].
- A dot in a URL or a filename split the sentence, so `typed` and `saved` after it were not claims (Codex, KAN-331) -> a dot that is not followed by a space stays in the sentence [guarded: `tests/agent/test_done_proof.py::test_a_dot_in_a_url_or_filename_does_not_end_the_sentence`].
- A batch type that failed after the text was sent was dropped, because only the between-chunk prefix was kept (Codex, KAN-331) -> `Batch failed on` keeps a child the same pre-input refusals would keep on their own, and `Type failed:` still counts the text [guarded: `tests/agent/test_done_proof.py::test_a_batch_child_that_failed_after_input_still_counts`].
- A failed `write_clipboard` inside a batch still became the text of a later paste (Codex, KAN-331) -> a batch child that failed to copy does not set the clipboard, and one that finished before a later failure still does [guarded: `tests/agent/test_done_proof.py::test_a_failed_batch_clipboard_write_is_not_a_copy`].
- A navigate or launch refused before it ran still counted, so `I launched Notepad` looked proven (Codex, KAN-331) -> `navigate blocked:` and a launch refused before the app starts are not evidence, and a launch that then failed still is [guarded: `tests/agent/test_done_proof.py::test_a_blocked_navigate_or_launch_is_not_evidence`].
- An OSWorld navigate that the VM cannot run still counted, because the refusal is `navigate is not supported on an OSWorld machine` (Codex, KAN-331) -> that sentence is a refusal, and a failure that may already have sent input still counts [guarded: `tests/agent/test_done_proof.py::test_an_unsupported_osworld_action_is_not_evidence`].
- `I typed "hello" into the "Search" field` required the field name to have been typed (Codex, KAN-331) -> a quote after into/in/on/to and before field, box, or a similar label is the control's name [guarded: `tests/agent/test_done_proof.py::test_a_quoted_field_name_is_not_the_typed_text`].
- An OSWorld connect error or 4xx (`OSWorld VM unreachable:`) never reached the VM, and the done check still counted the action (Codex, KAN-331) -> that detail is a refusal; `gave no good answer` and `unreachable after typing` still count what may have been sent [guarded: `tests/agent/test_done_proof.py::test_an_osworld_connect_error_sent_no_input`].
- Alt+F4 blocked before any key went down still counted as a press (Codex, KAN-331) -> `is blocked for safety` is a refusal, and a hotkey that failed after it was sent still counts [guarded: `tests/agent/test_done_proof.py::test_a_blocked_hotkey_is_not_a_press`].
- `I pasted "hello"` required a type action, so a successful clipboard copy plus ctrl+v looked unlogged (Codex, KAN-331) -> that paste types the text this run last copied [guarded: `tests/agent/test_done_proof.py::test_a_clipboard_paste_counts_as_typed_text`].
- A desktop type replaces the clipboard and does not put the old text back, so a later paste still looked like the earlier copy (Codex, KAN-331) -> a type clears the remembered clipboard text [guarded: `tests/agent/test_done_proof.py::test_a_clipboard_paste_counts_as_typed_text`].
- Earlier attempts were read after the final action, so a copy then Ctrl+V looked like a paste of nothing (Codex, KAN-331) -> earlier attempts are collected first, oldest first [guarded: `tests/agent/test_done_proof.py::test_a_clipboard_paste_counts_as_typed_text`].
- Ctrl+C and Ctrl+X replace the clipboard with a selection the log does not record, so a later paste still looked like the earlier copy (Codex, KAN-331) -> those shortcuts clear the remembered clipboard text [guarded: `tests/agent/test_done_proof.py::test_a_clipboard_paste_counts_as_typed_text`].
- A write that finished inside a nested batch was dropped when a later tool in that batch failed (Codex, KAN-331) -> the stopping nested batch is paired with the tool outputs that did run [guarded: `tests/agent/test_done_proof.py::test_a_nested_batch_keeps_the_tool_it_ran`].
- A type nested in a batch kept the text and dropped the focus click and Enter (Codex, KAN-331) -> those belong to every type leaf that ran, not only a direct child [guarded: `tests/agent/test_done_proof.py::test_a_nested_batch_type_keeps_the_focus_click_and_enter`].
- A dialog that stopped a nested batch after its click still counted the later type (Codex, KAN-331) -> `inner batch stopped at N` keeps only the children through that one [guarded: `tests/agent/test_done_proof.py::test_a_dialog_in_a_nested_batch_does_not_count_the_later_type`].
- A dialog three batches deep still counted the type after the click, because only the outer stop index was kept (Codex, KAN-331) -> each nested stop index is kept, inside out, and applied at that level [guarded: `tests/agent/test_done_proof.py::test_a_dialog_three_batches_deep_does_not_count_the_later_type`].
- `I saved the file` required a save shortcut, so a successful `write_file` looked unsaved (Codex, KAN-331) -> a write that succeeded is a save, and a failed one is not [guarded: `tests/agent/test_done_proof.py::test_a_successful_write_file_counts_as_saved`].
- A GitHub 504 on the sweep's setup gh calls aborted the cron, and a Codex receipt or a Real check comment waited for the throttled timer -> retry those setup calls on HTTP 5xx, and start the sweep from a chatgpt-codex-connector receipt (`codex-review-receipt:v1`) or a trusted comment that contains a Real check line.
- Repeated workflow_run completions each started a backup review, so a busy hour filled the runner queue -> those completions share one concurrency group and cancel the run they replace. A schedule stays in another group, so it does not cancel the workflow_run that is waiting out the one-hour deadline.
- The PR template put Real check after Proof, so a code block in Proof hid the line from the gate -> keep the Real check section above Proof (KAN-302, #490) [guarded: `tests/ci/test_pr_evidence.py::test_a_filled_template_keeps_its_real_check_when_proof_has_a_code_block`].
- The infra README told you to write Terraform plan files that .gitignore did not cover, and two custom roles could be created before the IAM API was on -> ignore every file the infra README tells you to write, and order every resource that needs a Google API after `google_project_service.apis` (depends_on or a reference) (KAN-311, #491) [guarded for README plan files and custom roles: `tests/ci/test_osworld_gcp.py::test_every_terraform_plan_file_the_readme_writes_is_git_ignored`, `::test_every_custom_iam_role_waits_for_the_apis`].
- The red-test check killed only pytest on a timeout and had no total time limit, so processes a test started kept running and several hanging modules could outlast the 20-minute job (Fable 5.2 and the verifier on #387) -> kill the whole process group on a timeout or any other exit while waiting, and keep every run inside one budget below the job limit; a module the budget cuts short is not red (KAN-281) [guarded: `tests/ci/test_red_test_check.py::test_a_timeout_kills_the_processes_the_test_started`, `::test_the_total_budget_cuts_runs_short_and_fails_closed`, `::test_an_interrupt_while_waiting_kills_the_process_group`].
- Windows mypy passed a Windows-only `subprocess` constant inside a conditional expression, and Linux CI's Type check failed (KAN-281, #492) -> branch on `sys.platform` with an if statement, which mypy narrows per platform, and run `mypy --platform linux` on platform code before pushing.
- A Windows test polled a pid file while PowerShell still had it open for writing, and Windows refused the read with PermissionError, so the test failed instead of polling again (CI run 49704387546) -> a test that polls a file another process writes treats a locked file like a missing one, inside the same time limit (KAN-199, #501) [drift check: `tests/agent/test_shell_stop_windows.py::test_aclose_run_kills_the_shell_and_its_child`].
- A test read its UTF-8 golden file with a bare `read_text()`, so on Windows (cp1252) an en dash in a saved message no longer matched and the Windows job failed (CI run 49716466359) -> a test that reads a text fixture passes `encoding="utf-8"` (KAN-339, #501) [drift check: `tests/core/test_key_names_table.py::test_every_surface_still_answers_as_before`].
- The pending check missed running, TBD, in-progress and a non-breaking space, and a needs-vickey PR never showed it (found by Fable 5.2 on #374, #393 and #399) -> match placeholder words with any space, hyphen or underscore, accept any non-newline space in the "who did what" prefix, and report the reason on a needs-vickey PR too (KAN-309) [guarded: `tests/ci/test_pr_gate.py::test_placeholder_words_are_flagged_on_a_who_did_what_line`, `::test_a_needs_vickey_pr_also_shows_a_pending_who_did_what_line`].
- The KAN-309 follow-up missed a stage list under a `## Who did what` heading or after `> -`, backticks, a table bar or `<b>`, a zero-width character inside a word, and (Codex) a formatted `**Review:** running`; its first fix also narrowed "running" to a whole status, so "Fable 5.2 (still running)" passed, and flagged results such as "Fable: not run (risky PR)" (Fable 5.2 on #494) -> read the section a label heads (to the next heading of the same level, or the next blank line), drop Unicode format characters, keep "running" flagged anywhere, and treat todo, waiting and not started/yet as placeholders only as a whole status (a table bar counts as a boundary: Codex), with "not run" a result; every bare label also scanned to the end of the body, so 65 KB of repeated labels took 15 s (the verifier on #494), and a hard-break regex took 24 s on a long run of spaces (Codex) -> end each section at the next label and check line endings with string methods, not a search (#494) [guarded: `tests/ci/test_pr_gate.py::test_kan_309_review_more_forms_and_placeholders_are_flagged`, `::test_kan_309_review_results_and_text_outside_the_section_are_not_flagged`, `::test_kan_309_review_a_body_of_repeated_labels_is_checked_in_linear_time`].
- About 345 `live_server` tests never ran in CI and went stale (a 501-character intent test expected 422 while the limit had become 4000) -> a test that CI never runs is moved into a CI job or deleted, and a CI job that needs a server fails, not skips, when it is down (KAN-286) [guarded: `tests/test_live_server_requirement.py::test_a_down_server_fails_when_the_switch_is_set`].
- The nightly report counted a skipped job as failed, and a PASS marker added by editing a comment started no sweep -> count only failure and cancelled as failed, start the sweep on edited comments (the trust conditions read the comment's author, so an edit by anyone else gains nothing), and test the sweep's `if:` by evaluating it, not by searching its text; a required check that never ran is named as such, whether its workflow did not start, failed to start or was skipped (a workflow run that fails to start has no jobs, so no check run carries `startup_failure`) (KAN-310, KAN-322) [guarded: `tests/ci/test_sweep_condition.py`, `tests/ci/test_nightly_ci.py::test_a_skipped_job_is_not_a_failure`, `tests/ci/test_pr_gate.py::test_not_ready`].
- An OSWorld import dropped every commit to hide a branch commit that was not measured -> record the commit the run checked out in the report and import that (KAN-306, #497) [guarded: `tests/evals/test_dashboard.py::test_an_osworld_run_records_the_commit_its_report_names`, `::test_an_osworld_report_with_no_commit_records_none`].
- The OSWorld runner imported Operon to read the model id, but it runs in OSWorld's own Python with no Operon, so the first save would have crashed and lost the paid report (Codex on #497) -> evals/osworld.py asks the --operon-python interpreter, once, and records None when it cannot say (KAN-306) [guarded: `tests/evals/test_osworld_model.py::test_main_never_imports_operon_settings_in_its_own_process`].
- A rejected done was logged as a successful step, so the next done could cite it as its own proof, a batch of only waits or looks counted as proof, a resumed run lost its earlier steps (memory held only the post-restart rows), and step lists misread ("steps 101,102,103" gave nothing, "steps 5,100" gave 5100, "In step 3, 5 files" cited step 5) (Codex, the verifier and Fable 5.2 on #496) -> proof-eligible steps exclude stops, waits, hand-overs, hover, screenshot_region, read-only structure calls, fresh-look skips, a step whose verification was not a success and a batch none of whose children that ran can be proof; the check merges the persisted run.jsonl with memory by step index; after "steps" a comma separates, and a later number joins a list only when no noun-like word follows (KAN-332) [guarded: `tests/agent/test_done_proof_loop.py::test_an_earlier_rejected_done_is_not_proof_for_the_next_one`, `::test_steps_that_show_nothing_are_not_proof`, `tests/agent/test_done_proof_kan332_fixes.py::test_a_restart_mid_run_keeps_the_earlier_steps_citable`, `::test_a_batch_of_only_waits_and_looks_is_not_citable`, `::test_a_batch_counts_only_children_that_ran`, `::test_a_hand_over_row_is_not_proof_and_reads_as_failed`, `::test_comma_lists_of_steps_are_lists_and_thousands_stay_whole`, `::test_prose_numbers_after_a_step_are_not_steps`].
- A Node test decoded its output with Windows' cp1252 and gave the first Node start only 30 s, so the Windows job failed twice (CI on commit edca40e, and run 49600003108) -> app.js tests decode with UTF-8 and set no short timeout (KAN-306, #497) [drift check: `tests/evals/test_dashboard.py::test_the_trend_tooltip_hides_a_missing_steps_count`].
- A test that called `python -m evals`'s `main()` left `logging.disable(WARNING)` and its environment variables set for the rest of the run, so later logging and settings tests captured nothing and failed (KAN-246, #498) -> a test that runs a command-line `main()` restores every process-wide setting it changes (wrap the env in `mock.patch.dict(os.environ)`, because pytest's `monkeypatch.delitem` records no undo when the name is absent, and restore `logging.root.manager.disable`) [drift check: `tests/evals/test_main_exit_code.py::test_scorecard_flag_writes_the_free_scorecard_and_keeps_the_exit_code`].
- A review caught new `noqa` and `type: ignore` suppressions added to make CI pass -> fix the type or the code instead; never add a suppression that hides a CI rule (#498).
- OSWorld's docker desktop booted on GitHub's free runner but its screenshot port never answered, because the runner does not load the NAT modules and the container fell back to usermode networking (runs 49651706600, 49655959398) -> load `ip_tables` and `iptable_nat` before starting the container, and keep the container's log when a boot fails (KAN-249, #498) [drift check: `tests/evals/test_osworld_free.py::test_the_probe_loads_the_nat_modules_before_it_boots_the_desktop`].
- `compare()` averaged per-call sizes and time per step unweighted while `build()` weighted them, so a real regression could read as better (Codex on #498) -> a comparison uses the same weighting as the number it compares (KAN-247, #498) [guarded: `tests/evals/test_scorecard.py::test_compare_size_averages_are_weighted_by_model_calls`, `::test_compare_time_per_step_is_weighted_by_steps`].
- The model-view tool fingerprint used Gemini's declarations for every backend, so a Claude or GPT tool change went unseen, and the Gemini list lacked give_up, the structure tools and the extra prompt notes (Codex on #498) -> fingerprint the list each backend really sends (null when it cannot be built offline), build the Gemini list the way the backend does, and read the answer format from the run's own loop key only, so a browser `model` backend cannot turn a desktop Gemini run into Claude (KAN-250, #498) [guarded: `tests/evals/test_replay_models.py::test_the_tool_fingerprint_is_the_list_each_backend_sends`, `tests/evals/test_replay.py::test_a_change_to_the_give_up_schema_shows_up`, `::test_turning_structure_on_shows_up`, `::test_a_desktop_gemini_run_is_not_a_model_run_when_only_the_browser_backend_is_model`].
- A free replay of a done-check run would have rebuilt the real done checker and made paid Gemini calls, because the recording holds only the computer-use answers (Codex on #498) -> a recording is refused when a setting turns on a model call it does not capture (the done check and the planner) (KAN-249, #498) [guarded: `tests/evals/test_replay.py::test_replay_refuses_a_recording_that_would_make_a_paid_call_before_any_client_is_built`, `::test_record_refuses_a_run_with_the_done_check_on`, `tests/evals/test_osworld_model.py::test_save_recordings_skips_a_done_check_run`].
- The KAN-252 rule named an `expected_score` field that no code read, and a new job holding `DATABASE_URL` inherited the workflow's `pull-requests: write`, hidden by an inline zizmor ignore (verifier on #498) -> a rule names only fields the code reads, and a new job gets its own minimal permissions instead of a scanner ignore (KAN-245, #498) [guarded: `tests/evals/test_osworld_free.py::test_expected_score_is_the_baseline_not_the_paid_run_score`] [drift check: `tests/ci/test_pr_gate.py::test_drift_a_free_workflow_grants_no_new_write_permission`].
- A bare `'..'` path in the dashboard test file failed the dashboard-folder build guard on ab6b05e -> the dashboard's tests read only files inside `dashboard/` (KAN-261, #502) [guarded: `tests/ci/test_pr_gate.py::test_the_dashboard_build_reads_nothing_outside_its_folder`].
- The dashboard write-statement check was case-sensitive and missed lowercase writes and writes after a URL on the same line, and a `^SELECT` check let "SELECT 1; DELETE ..." through -> match write keywords case-insensitively after stripping real comments only, and refuse any captured query with a write keyword or a `;` (KAN-261, #502) [guarded: `dashboard/tests/api.test.js` "the write-statement check sees lowercase writes and writes after a URL, not commented ones"].

## Dev workflow (Claude plans, Haiku scans, Sonnet codes)

For any code change, small ones too, follow the `pipeline` skill (`.claude/skills/pipeline/SKILL.md`, `/pipeline <task>`):
Claude (Opus) plans, Haiku scanners find, Sonnet `coder` subagents write the code (in isolated worktrees).
Codex is the independent review for a low-risk or risky PR (Vickey, 2026-12-08). A needs-vickey PR also gets a verifier (any model) and a Fable review before Vickey's decision.
A story that fixes a failure found in a paid run adds a free check that fails without the fix: a scripted scenario in `evals/scenarios.py`, or, for an executor fix, the failing task's recording `evals/recordings/osw_*.json` with `expected_score`; the PR body names it on a "Free guard:" line (KAN-252). A PR that fixes no paid-run failure needs no such line ("n/a" is also fine).
(Codex coded from 2026-12-06 to 2026-12-08; Vickey, 2026-12-08: back to the Sonnet coder. Codex still reviews every PR.)
The main session does not edit code, except under the light pipeline: a bug fix that changes one file (plus its test)
may skip the scanners and coders, and the main session writes it (a Lessons line for it here does not count as a
second file); the red test and the real $0 check still run
(Vickey, 2026-11-30, to cut token use). Fable reviews only needs-vickey PRs (Vickey, 2026-12-06). Each PR body names who did each step ("Who did what").
Every claim to Vickey (chat, PR body, Jira comment, review verdict) names its source (link, command output, `file:line`, test run) or says "not checked" (KAN-334).

**Merging (Vickey, 2026-11-26: "Every PR can auto-merge but no paid runs without my explicit approval").** This is the
full rule; AGENTS.md and docs/CLAUDE-CODE-REFERENCE.md point here.
- A PR may merge once every automated check is green (`REQUIRED_CHECKS` in `scripts/pr_gate.py`: every job in `ci.yml`,
  `security.yml` and `red-test.yml` except "Nightly report", which never runs on a PR; a test keeps the list complete), every Codex finding is answered (at most 3 Codex rounds, then ask Vickey; the Codex review after a Fable fix commit does not count; see the pipeline skill), its description has a "Real check:" line whose link is a successful workflow run or job of the head commit, or a comment that embeds one (KAN-298), and Codex's review of the head has no unresolved findings, or, on a low-risk or risky PR, a clean backup review of that head against main when Codex has not completed a review of it (KAN-337). A needs-vickey PR still waits for Vickey, and before an agent merges one by hand it must post a one-line comment on the PR quoting Vickey's "merge" for that PR (its number, where and when she said it) (KAN-336). The gate requires a successful "Operon verifier" check run on the head from the operon-verifier app (slug and App ID 5966259, both pinned in `scripts/pr_gate.py`; KAN-260, `docs/verifier-app.md`), and a risky PR also needs that app's "Operon top review" check run. A comment does not count.
- The PR gate (`.github/workflows/pr-gate.yml`, `scripts/pr_gate.py`, KAN-216/KAN-227) labels each PR `low-risk`,
  `risky` or `needs-vickey` (the PRs that wait for Vickey's own "merge": every workflow and action file except an edit to the four non-paid workflows, the paid-run machinery, the merge check and the Terraform in `infra/`, see the Paid-run exception below), and merges ready `low-risk` and `risky` PRs itself when the repo variable `OPERON_AUTO_MERGE`
  is `on` (it is). It leaves out the `Vercel` commit status on a PR that changes no file under `dashboard/` and no Vercel config file, and counts it when it cannot see the whole file or status list (KAN-320). The gate does the merging; agents never merge by hand, except that a story thread may run
  `gh pr merge --squash --match-head-commit <sha>` only while no open `auto-work-paused` issue exists, the gate has posted its "would merge" note
  (`<!-- operon-gate-trial: <head sha> -->`) for that exact head, the PR is not labelled `needs-vickey`, the app's "Operon verifier" check run passes on that head (and "Operon top review" too when the PR is risky), the PR description has a "Real check:" line whose link is a run or job of that head (or a comment embedding one), the branch does not conflict with main, and the thread
  has first run main's `scripts/pr_gate.py classify` on the PR's files itself and got `low-risk` or `risky` (a same-repo
  PR's own CI could post a fake note or remove labels, so the note and labels alone prove nothing). A fork PR is
  never merged by the gate. Never enable GitHub's own auto-merge (it is off repo-wide): it only waits for required
  checks and skips the verifier check runs. A `needs-vickey` PR is merged by hand only with `gh pr merge --squash --match-head-commit <sha>` and only when: no open `auto-work-paused` issue exists, Vickey wrote "merge" for that PR (by number), the quoting comment above is posted, every required check is green on that head, the description has a "Real check:" line whose link is a run or job of that head, and the branch does not conflict with main. The gate's would-merge note and a `low-risk` or `risky` classify result do not apply to it (KAN-336).
- While an open issue labelled `auto-work-paused` exists (Vickey wrote "pause"), the gate merges nothing and posts no would-merge or real-check notes, so no PR merges, and no agent merges by hand, even with an earlier would-merge note.
- Fable reviews only needs-vickey PRs (Vickey, 2026-12-06), and so does the verifier, which can be any model (Vickey, 2026-12-08). needs-vickey PRs are still never merged by the gate. The story-thread verifier and Fable are still the review before Vickey decides those. The auto-merge gate for a low-risk or risky PR requires the operon-verifier app's check runs (a successful "Operon verifier" check on the head, and "Operon top review" when the PR is risky; KAN-260). A plain risky PR merges on Codex's clean review of the head, or on a clean backup review of that head against main when Codex has not completed a review of it (KAN-337), together with those app check runs. A comment does not count. The needs-vickey review is in a fresh session that is
  not the coordinator and did not write or verify the change, so someone checks on Vickey's behalf. Post its verdict on
  the PR verbatim, with the marker, in its own comment. That Fable verdict comment is for her decision; the auto-merge gate does not trust it. Fix what it finds; once it passes on the head, post
  `<!-- operon-top-review: PASS <full head sha> -->` in that comment. Run the review once, at the end, on the final commit, not after every fix (Vickey,
  2026-11-30). If fixing its notes needs a new commit, re-run the verifier, a Codex review (the gate needs one on the
  head) and one more review on the new head. If that second review or its Codex review still finds problems, ask
  Vickey instead of starting another round. Any other new commit also needs a new review.
- **Paid-run exception (label `needs-vickey`).** Only a PR that could start or change a paid run, change the merge
  check, or change a Claude Code config file waits for Vickey, and so does a change to the cloud infrastructure paid
  runs use (`infra/`) (Vickey, 2026-11-26; shrunk 2026-11-30, "Yes": script, eval and skill changes that cannot start
  or fund a paid run still auto-merge, and the verifier and Fable review only needs-vickey PRs, so they do not wait for either review). A PR waits for Vickey to write "merge" for that PR.
  - Waits for Vickey (`needs-vickey`): `.github/workflows/**` and `.github/actions/**` (a rename into or out of them
    too), every one, whatever its text (a text check of workflow YAML kept missing tricks, so none is approved by
    scanning it), except an edit to the four non-paid workflows (`ci.yml`, `security.yml`, `red-test.yml`,
    `dashboard-data.yml`, `WORKFLOWS_FREE` in `scripts/pr_gate.py`), which is risky (Vickey,
    2026-12-02: they run no paid job, and every paid job waits for her Approve in the `paid-runs` environment; adding,
    removing or renaming one still waits); any `.claude/` folder at any depth or file in it other than a plain agent definition
    `.claude/agents/<name>.md` or a safe skill file `.claude/skills/<skill>/<file>.md`, and any `.mcp.json`; a plain
    agent definition also waits if it is not an ordinary file (e.g. a link), if it can't be read or is over 64 KB, if
    its frontmatter has anything beyond name, description, model, tools, isolation, color and effort (so no hooks or
    MCP servers; `tools` must be a plain comma-separated list of tool names), if its `name` is not its file name, if a
    body line is `---` or starts with `hooks:` or `mcpServers:`, and `.claude/agents/verifier.md` always waits (the
    verifier posts the pass check, so its definition is a merge input); the merge check (`scripts/pr_gate.py`, `tests/ci/test_pr_gate.py`, `docs/verifier-app.md`); `evals/**` except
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
    (`src/operon/models/usage.py`, `src/operon/core/settings.py`,
    `src/operon/agent/backends/model_adapter/registry.py`, `src/operon/agent/backends/model_adapter/models.yaml`,
    `src/operon/api/runtime_config.py`, `src/operon/api/runtime/services.py`, `src/operon/clients/**`,
    `src/operon/agent/backends/model_adapter/transports/**`, `src/operon/api/run_usage.py`, the run cost totals; `observer.py` is `risky`, as it only shows the totals
    `run_usage.py` computes and cannot change them, and so is `run_outcome.py`, the done label it shows); cloud infrastructure
    (`infra/**`, the Terraform and VM startup script: merging creates nothing, but it sets what the paid machines cost
    and may reach, KAN-279); a package with the same name as any listed `.py` file (`usage/` next to `usage.py`); any
    PR with 3000 or more changed files (the file list may be cut short).
  - Skill files (`.claude/skills/<skill>/<file>.md`) are read at the head commit. A removed skill file is risky
    without a read. Any other change waits if the file can't be read, is over 64 KB, has a byte-order mark or an odd
    control character, holds "!" followed by a backtick, or has a code-fence line (three or more backticks or tildes)
    that also holds "!". `SKILL.md` also waits if it has no frontmatter, a frontmatter beyond `name` (the folder name)
    and `description`, a body line `---`, or a body line starting `hooks:` or `mcpServers:`. A `SKILL.md` whose name
    is in another case (e.g. `skill.md`) waits. Any other skill `.md` file waits if it starts with a frontmatter. Any
    new skill file other than `.claude/skills/pipeline/SKILL.md` needs
    `test_every_tracked_claude_file_is_a_safe_plain_agent_definition` changed; that test is in the merge check's
    tests, so that PR waits for Vickey.
  - Risky, not Vickey: other GitHub settings files (`dependabot.yml`, `CODEOWNERS`, issue and PR
    templates), the rules files (`CLAUDE.md`, `AGENTS.md`, `docs/CLAUDE-CODE-REFERENCE.md`, any `CLAUDE.md` or
    `AGENTS.md` in a subfolder), plain agent definitions `.claude/agents/<name>.md`, safe skill files, and the free
    evals and script edits above.
  - When unsure, or when a file cannot be read, it waits. A `low-risk` label never overrides this; keep such a PR as
    a draft until Vickey says "merge".
- **No paid run without Vickey's explicit OK for that run and its cost:** no `/bench` comment, no manual start of
  `benchmark.yml`, `grounding.yml` or `osworld-bench.yml`, no local run with a real model key, and no PR whose own CI
  would use a model key. Approval is per PR and per run: an earlier "merge", a "yes" to another question, a green check,
  a clean Codex review or a reviewer PASS do not count. Every paid job runs in the `paid-runs` environment and waits for
  Vickey's Approve in GitHub (KAN-282); an agent never approves a waiting `paid-runs` run (no pending_deployments call, no
  bypass), even with her OK for the run. Agents act as Vickey's account, so the Approve button is a hard stop against a
  run starting by accident and a notification to her, but an agent's token could still approve through the API; the
  no-approve rule is what stops that. An agent never changes the `paid-runs` environment (reviewers, branch rule, bypass,
  secrets) and never adds a model key as a repo secret.
- Marker comments come from the same account that opens PRs, so they are only as trustworthy as the review behind them.
  Gate merges use `GITHUB_TOKEN` and start no push CI, so the `start-main-ci` job starts `ci.yml` on `main` after a sweep that merged (KAN-283).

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
`@pytest.mark.live_server` and keep the code path thin, since CI won't cover it.
`OPERON_TEST_SAFE_MODE=true` skips display baseline and servo calibration.

## Commits

Short imperative subjects with a prefix: `Fix:`, `Feat:`, `Docs:`, `CI:`, `Chore:`,
`Refactor:`. One line, specific.