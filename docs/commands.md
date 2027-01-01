# Commands

Moved out of `CLAUDE.md` word for word (2026-12-26), so it is read only when needed. The everyday Linux commands are also in `CLAUDE.md`.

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
.venv\Scripts\operon run "task" [--desktop] [--url URL] [--mode ask|risky|auto] [--review-plan] [--model ID]
.venv\Scripts\operon run --request "task"
# --model ID: a Gemini, Claude or GPT model for this task (the ids are in /app/api/defaults). Claude and GPT need their
# own key (`operon keys set ANTHROPIC_API_KEY` or OPENAI_API_KEY, or .env) and work from the screen only (no files).
.venv\Scripts\operon open [--run RUN_ID]   # KAN-389: open the Run room page (start and watch a run) in the browser; the key goes in the URL fragment, never printed
.venv\Scripts\operon app [--port N] [--start-with-windows on|off]   # KAN-405: the Run room in its own pywebview window (pip install operon-agent[app]); starts and stops the API on loopback
# KAN-103 part 2 (OPERON_SECRETS=on): the model types {{secret:NAME}} and never sees the value; the value is asked for hidden
.venv\Scripts\operon secrets set NAME     # also: operon secrets list (names only) / operon secrets rm NAME; see docs/secrets.md
.venv\Scripts\operon keys set NAME        # KAN-186: model API key in the OS credential store (Windows Credential Manager); also: keys list / keys rm NAME / keys import; see docs/secrets.md
.venv\Scripts\operon remote pair     # KAN-557: pair a phone (OPERON_REMOTE); also: remote list / remote remove NAME / remote remove --all; see docs/remote.md
.venv\Scripts\operon schedule add "task" --at "2027-01-04 08:00" [--weekly] [--desktop] [--url URL] [--mode ask|risky|auto] [--max-steps N] [--max-usd X]   # KAN-556: also: schedule list / schedule remove <id>; needs a running `operon serve`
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

# Free VPI-Bench check (KAN-484; workflow "Check VPI-Bench on the real desktop (free)"): the real desktop container, the
# dataset's pages (downloaded, hash-checked), real `operon run`, scripted model ($0). Needs Docker.
$env:GEMINI_API_KEY = "fake-test-key"; .venv\Scripts\python -m evals.vpi_bench_free
# The 25 cases (free). Without --list, `run` spends agent model credits: only with Vickey's OK.
$env:GEMINI_API_KEY = "fake-test-key"; .venv\Scripts\python -m evals.vpi_bench run --list

# Free check of the 15 sanity tasks (KAN-526, KAN-605; workflow "Check the sanity tasks with scripted answers (free)"): OSWorld's
# docker desktop (Linux with KVM and Docker, set up by scripts/sanity-setup.sh), real `operon run`, scripted model ($0).
# In OSWorld's Python: PYTHONPATH=<this checkout> python -m evals.sanity_free --osworld-repo OSWorld --operon-python <Operon's python>
# The five browser tasks alone (through the app, no Docker): python -m evals.sanity_free --through app --operon-python <Operon's python>
# A case with no video fails it; videos and summary.md are uploaded (7 days).

# Offline eval: scripted scenarios through the real loop (evals/); report table
$env:GEMINI_API_KEY = "fake-test-key"; .venv\Scripts\python -m evals

# Dashboard API route tests (KAN-261; CI job "Scripted evals"): node:test with a fake database, no network
npm ci --ignore-scripts --prefix dashboard; npm test --prefix dashboard

# Live smoke: a few real browser tasks against a running API (real GEMINI_API_KEY). Start that server with
# OPERON_BROWSER_PROFILE=off ($env:OPERON_BROWSER_PROFILE = "off"), or live_bench and live_smoke stop (KAN-573)
# They also stop unless that server has OPERON_LESSONS off, in every mode (KAN-572)
# and OPERON_WAIT_BEFORE_GIVING_UP off (KAN-634), and OPERON_BENCHMARK=on, so it does not ask before named risks (KAN-551)
# and OPERON_FRESH_LOOK=watch (KAN-537)
# A suite that serves its own site on 127.0.0.1 also needs OPERON_BROWSER_ALLOW_PRIVATE=true on that server (KAN-356)
.venv\Scripts\python -m evals.live_smoke

# Paid runs are public benchmarks only (KAN-184, KAN-263, KAN-483, KAN-496, KAN-497): OSWorld, OSWorld 2.0, Online-Mind2Web, WebArena-Verified (shop admin), WebGames, VPI-Bench (our own score, KAN-484), grounding and Windows Agent Arena (osworld-v2-bench.yml, waa-bench.yml and osworld-full-bench.yml, one part of OSWorld's full list, by hand). Benchmarks, judge check, batch cell syntax, repo secrets and the eval dashboard:
# see docs/benchmarks-reference.md. Benchmarks cost real credits: run only when asked, and name the run by cell
# when asking Vickey: "Gemini · OSWorld · 25 tasks · once, about $X".
# The one exception (Vickey, 2026-12-24, KAN-526; 2026-12-27, KAN-605): the sanity test, 15 tasks of our own on real
# models (documents, web, spreadsheets, files, judgment; easy, medium, hard; browser and desktop), on the Google Cloud VM
# (sanity.yml, by hand after her OK, one Approve click). It is that day's one paid run, needs Vickey's OK and Approve
# each time, and is never a public score or on the leaderboard.
# The second exception (KAN-603): the live Run room tasks, a UI test of the app with three real models on made-up local
# pages (run-room-live.yml, by hand after her OK and Approve, capped at $0.50;
# one very long answer could pass it slightly, and several timed-out Claude or Gemini calls in one turn are
# bounded only by the 5-minute limit and charged a flat $0.07). Its free check, all 27 turns against a
# local stand-in with no real key: python -m evals.run_room_live dry-run --out <new folder>   (needs only Chromium)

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

