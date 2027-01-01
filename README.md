<div align="center">

# Operon

**A vision-first computer-use agent for the browser and the desktop.**

By default Operon sees pixels. It reads the screen, picks a coordinate action, runs it and checks
the result. No DOM, no selectors, no accessibility tree in its screen perception. On the Gemini
computer-use backends the model can also use file and HTTP tools (`OPERON_TOOLS`, on by default)
and, with `OPERON_STRUCTURE=on` (off by default), read labelled controls and act on them by id.
Pixels stay the fallback ([RFC 0004](docs/rfcs/0004-hybrid-structure-tools.md)).

The focus is reliability you can measure: an agent engine, benchmarks, and a record of every
failure and its fix. It is not a consumer product.

[![CI](https://github.com/vickey-kapoor/Operon/actions/workflows/ci.yml/badge.svg)](https://github.com/vickey-kapoor/Operon/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.14+](https://img.shields.io/badge/python-3.14%2B-blue.svg)](https://www.python.org/downloads/)
[![Evals](https://img.shields.io/badge/evals-dashboard-8A2BE2.svg)](https://operon-evals.vercel.app)

</div>

## Highlights

- **Pixels by default.** Every GUI action targets screen coordinates, so the same agent drives web
  pages, native Windows apps and a Linux desktop.
- **Gemini computer use.** Runs use Gemini 3.5 Flash-Lite by default, which has computer use built in.
  Claude, OpenAI and open-weight models can be switched on instead ([configuration](docs/configuration.md)).
- **One thin harness.** The model makes every decision and its own "done" ends the run; no rules,
  guards or retries replace its action (the earlier Full harness was removed, KAN-183).
- **Safety around the loop.** A file guard and step budget on every run, and a trust gate (on
  by default) that blocks or asks a human before risky actions.
- **Measured.** A public OSWorld-Verified subset scored by OSWorld's own checkers (below), and
  Browser, Desktop and Hybrid task sets graded from app and machine state (Season 1), plus safety,
  grounding and cost tracking on an [eval dashboard](https://operon-evals.vercel.app).

## How it works

```mermaid
flowchart LR
    S[Screenshot] --> M[Model picks one action] --> G[Safety gate] --> E[Executor] --> S
    M -- done --> V[Verify against the task] --> R[Result]
```

One loop serves both environments. The API drives it one step at a time, so a run can be
paused, resumed or handed to a human between steps. See [architecture](docs/architecture.md).

## Focus: the test bench

Since November 18, 2026, Operon is an agent engine plus a personal test bench for benchmarks
and failure analysis. The current goal is to beat the top full-pass score on the
OSWorld 2.0 leaderboard (44.4%, November 2026); Operon has no OSWorld 2.0 score yet.
The work follows one loop:

```mermaid
flowchart LR
    F[Find a failure] --> U[Understand it] --> X[Fix it] --> R[Re-run] --> N[Show the numbers] --> F
```

- **What exists today.** The engine, the benchmark suites with their own pass/fail checks, a
  per-step record of every run (screenshots before and after, the model's prompt and answer, the
  action, the verification result, and each step's start and end time; see
  [logging](docs/logging.md)), free replay of
  a recorded run through the current code with no model calls ([`evals/replay.py`](evals/replay.py)),
  and the [eval dashboard](https://operon-evals.vercel.app).
- **What is planned.** A test bench on top of those: pick benchmark tasks, watch them run, see
  every miss with its cause, check a fix against the exact failing run, compare runs side by
  side, and export a write-up with the score, each miss and why, the fix, and cost and time
  per task.

## Try it (5 minutes)

You need Python 3.14+ and a free [Gemini API key](https://aistudio.google.com/apikey).

**1. Install** from source:

```bash
git clone https://github.com/vickey-kapoor/Operon.git && cd Operon
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
playwright install chromium
```

**2. Set your key**. On Windows the recommended way keeps it in Credential Manager instead of a plain-text file:

```
.venv\Scripts\operon keys set GEMINI_API_KEY
```

(or just `operon keys set GEMINI_API_KEY` with the virtualenv active). It asks twice and shows nothing while you
type or paste. Then `operon keys list` should show `GEMINI_API_KEY: Credential Manager`. If you already have a
`.env`, run `operon keys import` and delete the lines it lists. Or, instead, copy `.env.example` to `.env` and put
your key in `GEMINI_API_KEY`.

**3. Run a task**:

```bash
operon run "Find the population of Paris on Wikipedia" --url https://en.wikipedia.org
```

A browser window opens and Operon works through the task from screenshots alone, printing each
step. Before a risky action (placing an order, a payment, deleting an account), it stops and asks:
`y` to approve, `n` to decline, `t` to take over. Ctrl+C takes over at any time. It ends with a
short report of what it did.

![Operon finding the population of Paris on Wikipedia, from screenshots only](docs/assets/demo.gif)

That run took 2 model steps and 23 seconds. A task like this costs a few cents of Gemini calls on your key.

**Next:** `operon serve` starts the API, which `operon run --request` and other clients drive. Add `--desktop` to `operon run` to drive
desktop apps instead of the browser (it moves your real mouse and keyboard); `operon envs` lists the
machines a desktop run can use ([environments](docs/environments.md)). More in the
[API guide](docs/api.md#operon-run-and-the-run-api).

**Later or every week (KAN-556):** `operon schedule add "Read me the news" --at "2027-01-04 08:00" --weekly` (or tick
**Run it later** under **Options** in the Run room). It runs only while `operon serve` or `operon app` is running.

**The Run room (KAN-389):** with `operon serve` running, `operon open` opens a local page in your browser where you type a task,
press Start, and watch the run with a live view. **Options** picks a hidden browser or the desktop, when Operon asks you
first, the plan first and a later time; **Tools** switches Operon's abilities on or off for your next task (KAN-639); the **+** in
the task box adds files or a folder. Each run has its own address (`/app/runs/<id>`) that reopens
after a reload. A task's page is a chat beside Operon's screen. Your tasks are listed down the left on the home page, behind the
**Task history** button on a task's page, and behind **Your tasks** in a narrow window. `operon open --run RUN_ID` opens one run.
The page is served from loopback only. The command passes your access key (the API key) to the page in the address fragment (never printed,
never sent to the server), and the page keeps it in the browser and removes it from the address at once. Without it, the page asks you
to paste the access key (one from the `API_KEYS` setting, or the generated `.var/api-key` file).
Tick **Show me the plan first** (under **Options**) to see the model's plan before anything runs (KAN-393): edit it (one step per line), ask for
a new one, or start with it. OKing the plan approves no action. `operon run --review-plan` asks the same in the terminal.
**Compare** on an ended task puts two runs side by side, and **Run again with changes** there starts a new one to compare.
The **Take over** button under Operon's screen takes over a running task (KAN-392): on a browser run your clicks, keys and scroll on the
live image go to the run's browser; on a desktop run you use your own mouse and keyboard. **Hand back** resumes the run.

**Its own window (KAN-405):** `operon app` starts the API on loopback in the same process and shows the Run room in a small window
(pywebview, which uses Edge WebView2 on Windows 11, so no second browser engine). Closing the window stops the server. Needs the
optional extra: `pip install operon-agent[app]`. `--port N` picks the port; `--start-with-windows on|off` adds or removes the one
"Operon" value under `HKCU\...\Run` (Windows only, off by default). A start with Windows runs outside the checkout, so its `.env` is not found: store the model key with `operon keys set`. `operon serve` and `operon run` are unchanged.

Browser runs stay signed in between tasks: sign in once with `operon browser-profile open`. Operon
keeps a profile of its own, never your everyday Chrome profile. A kept sign-in also means a task
tricked by a web page could act as you there, so sign in only where you accept that, or set
`OPERON_BROWSER_PROFILE=off` ([configuration](docs/configuration.md)).

Operon's browser does not open local or private addresses (localhost, your home or office network) unless you set
`OPERON_BROWSER_ALLOW_PRIVATE=true`; cloud-metadata addresses never open.

Or, with `operon serve` running, give it a task over HTTP:

```bash
curl -X POST http://127.0.0.1:8080/run-task \
  -H 'Content-Type: application/json' \
  -H "X-API-Key: $(cat .var/api-key)" \
  -d '{"intent": "Search Wikipedia for Alan Turing and open his article", "start_url": "https://www.wikipedia.org"}'
```

(The key file is `.var/api-key` in a source checkout and `~/.operon/api-key` when installed with pip.)

> [!WARNING]
> Desktop runs control your real mouse and keyboard. Use a machine you can spare, or a VM.
> The trust gate (`OPERON_TRUST_GATE`, on by default) pauses for approval before risky actions;
> set `OPERON_TRUST_ALLOW_DOMAINS` to pin browser runs to the sites you expect
> ([configuration](docs/configuration.md)). The API requires the key it generates in
> `~/.operon/api-key` (`.var/api-key` in a source checkout), or one from `API_KEYS`.

## OSWorld result

On a fixed 25-task subset of [OSWorld-Verified](https://os-world.github.io/), Operon completed
**21 of 25 (84%)**, scored by OSWorld's own checkers rather than by Operon, for about $1.50 of
model credits (an estimate: the run was recorded as about $3 at a price Google no longer charged).

![Operon on OSWorld-Verified: Gemini 21, GPT 21, Claude Sonnet 5.5 20 of 25](docs/assets/osworld-three-models.svg)

- **Other models.** The same 25 tasks, same settings: GPT (`openai-computer-use`) also scored
  **21 of 25**, and Claude Sonnet 5.5 scored **20 of 25** (runs on the Google Cloud VM, KAN-224; these two
  scores come from the project's run notes, not from a report file in this repo).
- **Subset rule.** 25 tasks drawn from the OSWorld-Verified task list with seed `20261115`,
  stratified by domain, skipping proxy, Google-account, infeasible and Thunderbird tasks. The
  list was fixed before any run ([`evals/osworld_subset.json`](evals/osworld_subset.json)).
- **Settings.** Gemini computer use (asked for as `gemini-3.5-flash`, then the default), thin harness, tools off,
  auto-confirm on, 50-step cap per task, one full run (no best-of-N).
- **Caveats.** A single run on a small subset, so treat it as a snapshot rather than a
  leaderboard entry. In an earlier one-task test run a Chrome task scored 0, most likely because
  we checked its result before Chrome had saved its settings; we then added OSWorld's own 20-second
  wait before scoring. The 21 of 25 is from one full run with that wait in place, with no
  re-scoring. Four tasks failed: one Chrome, one Calc, one Impress and one multi-app task (the
  last never started because its instruction was over our old task-text limit, since raised).
- **Reproduce.** On a Linux machine with Docker (KVM recommended), a Gemini API key in
  `GEMINI_API_KEY`, and an [OSWorld](https://github.com/xlang-ai/OSWorld) checkout (setup in
  [docs/osworld-runner.md](docs/osworld-runner.md)). With no `--limit` it runs all 25 tasks of
  the fixed subset:

  ```bash
  python -m evals.osworld --osworld-repo ~/OSWorld --max-cost-usd 8
  ```

  The full run costs about $1.50 until 2026-12-31 and about $3 from 2027, estimated from Gemini's prices. (Our own runs go through a manual GitHub Actions workflow on a
  Google Cloud VM, which others can't use; the command above is the way to reproduce it.
  Every paid run waits for the owner's approval in GitHub, and none starts on a schedule.)

## Status

Operon runs browser, desktop and hybrid (desktop plus browser) tasks with Gemini computer use.
On the Season 1 core sets Gemini scored 9 or 10 of 10 in most cells (graded in November 2026,
before the Full harness was removed, so the grid has Thin and Full columns), and it completed
21 of 25 on the OSWorld-Verified subset above.

What stays: the engine, the environments, the run API and live view, the safety gates (trust
gate, approvals, takeover, secrets vault), evals, replay, the dashboard and CI.

Checks on every pull request: tests, browser and desktop end-to-end tests, live server tests,
scripted evals, lint, type check, security scans, workflow lint and a "red test" check (the PR's new tests must fail without its fix). A PR gate labels each PR by
risk and merges low-risk and risky PRs once checks and reviews pass; it never merges PRs that touch the paid-run machinery, which are merged by hand after two more reviews, and every paid run waits for the owner's approval.

Removed on 2026-11-18: parts built for an earlier product direction (the Python SDK, YAML
task files, the MCP server, `operon setup`, the task page, the built-in browser and new PyPI
releases). They remain in the git history.

## Documentation

| Topic | |
|---|---|
| [Configuration](docs/configuration.md) | Model keys, backends, every setting |
| [Environments](docs/environments.md) | Where a desktop run happens (your PC, a container, a VM) and `operon envs` |
| [Secrets](docs/secrets.md) | Model keys in Credential Manager and the secrets vault |
| [Logging](docs/logging.md) | What each run records and where |
| [HTTP API](docs/api.md) | Routes for browser and desktop runs, the live stream, auth |
| [Evaluation](docs/evaluation.md) | Latest results, benchmark suites, batch cells (paid runs are OSWorld, OSWorld 2.0, Online-Mind2Web, WebArena-Verified, WebGames, VPI-Bench (our own score), grounding and Windows Agent Arena only, except our own 15-task sanity test, `sanity.yml`, on the Google Cloud VM, started by hand after Vickey's OK, and the live Run room UI test, `run-room-live.yml`, capped at $0.50), cost caps, dashboard |
| [Architecture](docs/architecture.md) | The control loop, backends, policy, verification and recovery |
| [Cost](docs/cost.md) | What a run costs and how to cut it |
| [Real check](docs/real-check.md) | The "Real check:" line every pull request needs: a free, real run of the change |
| [Azure desktop runner](docs/azure-desktop-runner.md) | Running the desktop benchmark on a cloud Windows VM |
| [OSWorld runner](docs/osworld-runner.md) | Setting up and running the OSWorld-Verified subset on the Google Cloud VM |
| [Reports](docs/reports/) | Benchmark write-ups, including the [Season 1 grid](docs/reports/season-1-grid.md) |
| [RFCs](docs/rfcs/) | Design proposals |

## Development

```bash
pip install -e ".[dev]"                                   # editable install with test tools
GEMINI_API_KEY=fake-test-key python -m pytest tests -n auto -q   # offline, no browser, a few minutes
ruff check src tests evals --select E,F,W,I --ignore E501
```

```mermaid
flowchart LR
    P[Claude plans] --> C[Sonnet codes] --> T[Tests, lint, types] --> R[Real $0 run] --> X[Codex review] --> G[PR gate merges]
```

Also run `mypy` before a PR. Every code change follows the pipeline: Claude (Opus) plans, a Sonnet coder writes the
code, Codex's clean review of the head is the independent review for an ordinary PR, and a real $0 run of the change is linked in the PR
(a one-file bug fix may use the light pipeline, where Claude writes the fix itself; the real $0
check still runs). A needs-vickey PR that touches paid runs, costs or the merge check also gets a verifier and a Fable review before it is merged.
The step list is in the [pipeline skill](.claude/skills/pipeline/SKILL.md).
See [CONTRIBUTING.md](CONTRIBUTING.md) and [AGENTS.md](AGENTS.md) for conventions and how to report agent failures.

## License

[Apache 2.0](LICENSE)
