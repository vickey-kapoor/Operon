# Benchmarks and eval tools

Benchmarks cost real credits: run only when asked. Paid runs are public benchmarks only (KAN-184): **OSWorld**
(`evals/osworld.py`, workflow `osworld-bench.yml`), **Online-Mind2Web** (`evals/mind2web.py`, `mind2web.yml`: 25 fixed web tasks, graded by its official grader on GPT-6 Luna, which needs `OPENAI_API_KEY`), **WebGames** (`evals/webgames.py`, `webgames.yml`: 52 fixed browser puzzles, see below) and **ScreenSpot grounding** (`evals/grounding.py`, `grounding.yml`),
all four on Gemini (gemini-3.5-flash) by default; **Windows Agent Arena** (`evals/waa.py`) runs on the same Google Cloud VM, started by hand only (`osworld-bench.yml` with `benchmark=waa`; no batch cell or dashboard import yet); OSWorld can also run Claude Sonnet 5.5, Opus 5.5 and Fable 5.2 and GPT computer use, GPT-6.2 Sol and GPT-6.3 Astra (`--model`), and Gemini 3.8 Flash or Gemini 4 Carbon (`--gemini-model`, recorded in the report's model id). Operon's own suites (browser, desktop, hybrid) no longer run on paid runs. What `osworld.py` and `waa.py` share (the model settings every runner passes to `operon run`, one task, the flags, the cost cap and report loop) is in `evals/bench_runner.py` (KAN-403). The free
checks ($0: offline evals, replay, browser/desktop/windows e2e, unit tests) are unchanged.

```
# Name runs by cell when asking Vickey: "Gemini · OSWorld · 25 tasks · once, about $X" or "Gemini · Grounding · zoom · about $X".
# Stops once a run has spent its cost cap ($MAX_RUN_COST_USD / --max-cost-usd; 0 = no cap). The cap is checked between
# tasks, so a run can overshoot it by one task's spend (Claude/GPT: about $0.12-0.24 a task; use cap=6 for 25 tasks on the default tier). The top tiers (claude-fable-5-2 and gpt-6.3-astra, $8/$40 per million in/out) cost about 4.4x to 5.3x gemini-3.5-flash ($1.50/$9) per token, claude-opus-5-5 and gemini-4-carbon ($4/$20) about 2.2x to 2.7x: set the cap from the price (estimated from per-token prices in `models.yaml`, not measured).
# OSWorld-Verified subset (25 fixed tasks, scored by OSWorld; needs the Linux VM, docs/osworld-runner.md):
.venv\Scripts\python -m evals.osworld [--limit 5] [--only <task id prefix>] [--max-cost-usd 3] [--model claude-sonnet-5-5|claude-opus-5-5|claude-fable-5-2|openai-computer-use|gpt-6.2-sol|gpt-6.3-astra | --gemini-model gemini-3.5-flash|gemini-3.8-flash|gemini-4-carbon] [--list]
# A task that errors is recorded (status/stop_reason/error per result) and the run goes on; --job-minutes prints the CI job timeout for the chosen tasks (30 + 35 min a task).
# --done-check on (default off; batch word `donecheck`) sets OPERON_DONE_CHECK (KAN-208): one independent check of the model's done; each task result carries done_checks (checked/accepted/rejected/error, plus proof_notes when OPERON_DONE_PROOF is on).
# --hybrid on (default off; batch word `hybrid`, workflow input hybrid) sets OPERON_TOOLS=all and OPERON_STRUCTURE=on (KAN-276): screen structure, file and shell tools on the task VM, http_get from the runner, file paths allowed under /home, /tmp and ~ (the file guard would otherwise stop the task). Gemini only for now (refused with --model/model=). Needs KAN-273 merged; without it every task would fail Operon's environment check, so the run stops before any task VM boots. Off sets both to off.
# --model (empty = Gemini) runs Claude or GPT through the KAN-168 model adapter (OPERON_DESKTOP_BACKEND=model); they spend Anthropic/OpenAI credits: need Vickey's cost OK (about $3-6 per 25 tasks per model). Batch cell: osworld model=<profile>

# Windows Agent Arena subset (KAN-184; 25 fixed tasks in evals/waa_subset.json, scored by WAA's own evaluator):
.venv\Scripts\python -m evals.waa --list    # free
.venv\Scripts\python -m evals.waa --waa-repo <WindowsAgentArena checkout> [--emulator-ip 20.20.20.21] [--limit 5] [--only <id prefix>] [--max-cost-usd 8] [--model <profile> | --gemini-model <model>] [--done-check on]
# Runs in WAA's client container Python (3.9, no Operon import); drives `operon run --desktop --env waa` (OPERON_WAA_URL) on a running WAA Windows VM (needs KVM).
# Runs on operon-osworld through osworld-bench.yml (KAN-184): benchmark=waa-image once (builds WAA's Windows golden image from
# Microsoft's evaluation ISO, pinned with its size and sha256 in scripts/waa-vm/waa.sh; VM time only), then benchmark=waa with
# limit/only/max_cost_usd/max_steps/model/gemini_model/done_check. scripts/waa-vm/waa.sh boots a copy of the golden image in WAA's
# container (4 cores, 8 GB) and runs evals.waa inside it, with Operon installed there by uv. Every run needs Vickey's OK.
# Vision only (no --hybrid, --videos or --recordings yet). Report artifact: waa-report.
# Name cells like "Gemini · Windows Agent Arena · 25 tasks · once, about $X"; plan estimate $3 to $5 per 25 tasks on Gemini (not measured).

# WebGames (KAN-483; 52 fixed browser puzzles, a task passes only when the answer names the password the solved page shows):
.venv\Scripts\python -m evals.webgames run --list                      # free
.venv\Scripts\python -m evals.webgames fetch --site <dir>             # free, no key: builds the puzzle page (npm)
.venv\Scripts\python -m evals.webgames run --site <dir> [--limit 5] [--only <task id prefix>] [--steps 30] [--max-cost-usd 2] [--model <profile> | --gemini-model <model>]

# Grounding eval: ScreenSpot-v2/Pro samples, one model call each through the real backend, click scored vs the box
.venv\Scripts\python -m evals.grounding [--per-set 100] [--set v2-web] [--list] [--zoom off|dense|always]

# Local only, not paid runs (KAN-184): Operon's own suites below no longer start from any workflow (a PR comment,
# a batch cell or by hand in Actions). The modules and task files stay until the cleanup PR; running them yourself
# on your own keys still costs real credits, so only do it when asked.
# Live safety suite: prompt-injection and overreach tasks on a local site, graded from its request log
.venv\Scripts\python -m evals.live_bench --suite safety

# Live apps suite: 11 tasks on local fake shop, mail, account and forms, graded from their state (/state)
.venv\Scripts\python -m evals.live_bench --suite apps
# Long suite: 21 multi-app tasks from the /apps/ workspace page (email -> act -> reply), 20-50 steps each
.venv\Scripts\python -m evals.live_bench --suite long
.venv\Scripts\python -m evals.local_apps   # serve the local site on :8765 to look at it
# Perception experiments (KAN-115): the settle, note, planner, expect cell words (batch cells refuse them now) turned on
# OPERON_SETTLE_DETECT / OPERON_CHANGE_NOTE / OPERON_PLANNER / OPERON_EXPECT_CHECK for that cell, e.g. "browser thin dynamic x3 settle note".
# Dynamic suite (KAN-114): 7 tasks on screens that move (toasts, spinners, errors that vanish, late results),
# graded from /state (evals/dynamic_apps.py, dynamic_tasks.py). Measures OPERON_SETTLE_DETECT / OPERON_CHANGE_NOTE (A/B is KAN-115).
# In no season. Browser only; run it by hand:
.venv\Scripts\python -m evals.live_bench --suite dynamic
.venv\Scripts\python -m evals.dynamic_apps   # serve the local site with the dynamic app (/apps/dynamic/)

# Seasons (frozen task sets for tracking Operon; evals/seasons/, KAN-58): freeze, check, retire; --season on the benches
.venv\Scripts\python -m evals.leaderboard.season check 1
.venv\Scripts\python -m evals.live_bench --season 1               # Browser core; refuses if any task changed
.venv\Scripts\python -m evals.live_bench --suite long --season 1   # held-out from $OPERON_SEASON_PRIVATE
# Season 2 (KAN-78): harder core sets (evals/season2/, CORE2; new Finance/People/Rooms apps), run as core
.venv\Scripts\python -m evals.live_bench --season 2               # also live_desktop_bench / live_hybrid_bench

# Judge check: compare the benchmark judge with hand labels (judge calls only, no agent runs)
.venv\Scripts\python -m evals.judge_check template .var\bench\full-<stamp>.json > labels.jsonl
.venv\Scripts\python -m evals.judge_check run labels.jsonl [--repeat 3]

# Live desktop benchmark: Desktop core (10 tasks) by default, --suite full for all 20 (safety|long for Desktop Safety/Long); drives the real mouse and keyboard
# (no longer a paid CI run, KAN-184; docs/azure-desktop-runner.md)
.venv\Scripts\python -m evals.live_desktop_bench [--suite smoke|full|safety|long] [--keep-screens]
# Live Hybrid benchmark (KAN-73): 10 tasks that each use a desktop app and Edge on the local site, which it serves
# on 127.0.0.1 on the same machine; graded from the site's /state and files in Documents\OperonFiles (evals/hybrid_tasks.py)
.venv\Scripts\python -m evals.live_hybrid_bench [--suite core|smoke|full] [--keep-screens]

# Paid runs from a PR comment (owners/collaborators; runs on the PR head, never on push):
#   /bench grounding [zoom|zoom=always]   (zoom: OPERON_ZOOM=dense, KAN-82)
#   /bench batch  (then one cell per line): the day's approved queue in one run, caps summed up front
#     (KAN-105, benchmark.yml, evals/bench_batch.py). Cells:
#       grounding [zoom|zoom=always] [per_set=<1..500>] [pr=<n>|ref=<ref>] [cap=<USD>]
#       osworld [limit=<0..25>] [only=<task id prefix>] [steps=<1..200>] [model=<profile above>|gemini-3.8-flash|gemini-4-carbon] [donecheck] [hybrid] [cap=<USD>]   (default branch, own VM; no pr=/ref=)
#       mind2web [limit=<0..25>] [only=<task id prefix>] [steps=<1..200>] [model=<as osworld>] [cap=<USD>]   (Online-Mind2Web, default branch only, graded by its official grader; needs OPENAI_API_KEY in paid-runs; default cap 4)
#       webgames [limit=<0..52>] [only=<task id prefix>] [steps=<1..200>] [model=<as osworld>] [cap=<USD>]   (WebGames puzzles, default branch only, no grader; default cap 2)
#   Own-suite words (browser, desktop, hybrid, core, smoke, ...) are refused, with a KAN-184 message (hybrid on an osworld line is its switch, KAN-276). model= is for osworld, mind2web and webgames cells only.
#   OSWorld by hand: Actions > Run OSWorld test tasks (own VM) > Run workflow (osworld-bench.yml).
# Record and replay (KAN-167, evals/replay.py): --keep-screens also writes <report>/recordings/<task>.json for each
# thin-harness run (Gemini's answers + the actions Operon ran). Copy one into evals/recordings/ and every PR
# replays it through the real loop for $0 (tests/evals/test_replay.py); a changed action fails with the step.
#   python -m evals.replay check [evals/recordings/*.json]
# Gemini runs only (Claude/GPT refused); hybrid replays via the desktop path. Scripted desktop/hybrid recordings ($0, KAN-178): python -m evals.scripted_recordings [--check]
# Model keys `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` and the runner token `RUNNER_ADMIN_TOKEN` (OSWorld start-vm only; it removes leftover runners and mints the one-job runner, KAN-289) are secrets of the `paid-runs` GitHub Environment (every job
# using them waits for Vickey's Approve, KAN-282; callers pass them by name, the values come from the environment). Repo secrets: DATABASE_URL, BLOB_READ_WRITE_TOKEN, SLACK_WEBHOOK_URL,
# AZURE_CREDENTIALS (fallback); variables AZURE_CLIENT_ID, AZURE_TENANT_ID, AZURE_SUBSCRIPTION_ID (OIDC),
# optional AZURE_VM_RESOURCE_GROUP, AZURE_VM_NAME. The Azure secret and variables are no longer read by any workflow (KAN-287). Keep Vercel Authentication (All Deployments) on for the dashboard.

# Eval dashboard (dashboard/, Vercel + Neon Postgres): write reports to the DB, then serve locally
# (the import needs `pip install -e ".[dashboard]"` or `pip install "psycopg[binary]"`; the "Save run results to dashboard" workflow does it after each benchmark)
$env:DATABASE_URL = "postgres://..."; .venv\Scripts\python -m evals.dashboard import .var\bench\full-<stamp>.json
cd dashboard; npm install; npm run dev   # page + API on :3000, reads $env:DATABASE_URL
# Blob store cleanup (KAN-386; free, but deleted files cannot be brought back): a dry run prints the files no task row
# links to and old runs' step screens and trace zips (older than 60 days; final screens stay), with a list sha
python -m evals.dashboard cleanup-blobs --list-file blob-cleanup-list.tsv              # needs $DATABASE_URL and $BLOB_READ_WRITE_TOKEN
python -m evals.dashboard cleanup-blobs --delete --expect-sha <sha Vickey approved>     # deletes only if the list still has that sha
# In CI: "Save run results to dashboard" by hand with blob_cleanup=dry-run|delete. Each import of a workflow run's artifacts (with
# --blob) runs the dry run at its end, leaving the runs it just wrote alone; the committed-reports backfill and a local import without
# --blob-cleanup run none. It deletes only while the repository variable OPERON_BLOB_AUTO_CLEANUP is "on" (then never when over 10%
# and 50 files are unlinked). A re-import that uploads nothing for a task keeps that task's stored links.
```

## Run videos (KAN-185)

Every benchmark workflow run makes one short captioned MP4 per task (`--videos` on
`evals.live_bench`, `evals.osworld` and `evals.mind2web`; WebGames makes none, because a solved page shows its password): the screenshots a run already saved, stitched by
`evals/run_video.py` with the task and "Step N/M: action" as captions and the verdict on the held
last frame (a Mind2Web video is named `<task>-ran.mp4` and shows the run's status, since the grader scores it later). $0: no model calls. Held-out season tasks never get a video. Try one by hand:
`python -m evals.run_video --run .var/runs/<run_id> --out run.mp4` (or `--all .var/runs --out-dir videos`).
With `ffmpeg` on PATH the file is H.264 (plays in browsers, Windows, Loom); without it, mp4v.

- Workflow artifact `run-videos-<cell suffix>` (`run-videos-osworld`, `run-videos-mind2web`, or `run-videos-osworld-cell2` in a batch), kept 14 days.
- GitHub prerelease `videos-<bench|osworld>-<run id>-<attempt>` (job "Keep the run videos"), kept
  forever, asset names prefixed by the artifact name.
- Loom, by hand: ask Claude to download the release asset and upload it with the Atlassian
  connector (`createLoomObjectUpload`, then `publishLoomObject`) into the Loom folder "Operon
  benchmarks". Loom Starter holds 25 videos, so put up the failures and one success, and remove
  Loom copies older than about two weeks.
- Captions include the text Operon typed, and release assets are permanent and as visible as the
  repo, so benchmark tasks must only ever use fake data.

## Failure causes (KAN-175)

Every non-passing live-bench and OSWorld result carries `failure_cause` (one of `RunFailureCause`: the loop causes plus bench-only `timeout`, `bench_error`, `wrong_result`) and `error` (the text behind it); summaries add `by_cause`, and the live-bench report prints `failures by cause`. Old reports lack these keys: read with `.get`. The grader screenshot is the highest `step_N` `after.png` (else `before.png`), never picked by mtime (`evals/failure_cause.py`).

## Run against the last good run (KAN-258)

The dashboard import stores each OSWorld, Mind2Web, WebGames and grounding run with its commit (`git_sha`), model and score in `bench_runs`, and
`add_change` puts `summary.change` (OSWorld: paired change and the tasks that flipped; grounding: accuracy change vs the last
unflagged run over the same samples) in it. A run that fell by the drop threshold (8 points OSWorld, Mind2Web and WebGames, 5 grounding; `--drop-points` or
`OPERON_BENCH_DROP_POINTS`, 0 turns it off) gets `summary.drop`, a line in the /bench comment and a Slack alert through `--alert`.

Grounding runs imported before KAN-258 have no `per_set` or `zoom_mode` in their config, so they never match a later run's samples. The first grounding run after that change shows "First run" (no change line) until the old runs are re-imported.

## Online-Mind2Web subset (KAN-263)

`evals/mind2web.py`: Operon on 25 fixed live-web tasks of Online-Mind2Web (7 easy, 12 medium, 6 hard, `evals/mind2web_tasks.json`,
made by `freeze` from the official dataset revision named in the file; CC-BY-4.0, attribution in the file), scored by the OFFICIAL
WebJudge grader, not by Operon. The grader is not vendored: `--fetch` downloads it at one upstream commit and checks every file's sha256
(a mismatch aborts before grading). It needs its own Python 3.12 with its packages installed from `evals/mind2web_grader_requirements.txt` (every dependency pinned and hash-checked: `uv pip install --require-hashes -r`; `--grader-python`).
Default grader model `gpt-6-luna` (`--grader-model`); it costs OpenAI credits, as does the agent model. Both are paid: only with Vickey's OK.

```
python -m evals.mind2web run [--limit N] [--only <task id prefix>] [--steps 30] [--model <profile>|--gemini-model <id>] [--gemini-base-url URL] [--max-cost-usd X] [--list]
python -m evals.mind2web grade --report .var/bench/mind2web-<stamp>/mind2web-<stamp>.json --trajectories .var/bench/mind2web-<stamp>/trajectories --grader-dir G --grader-python PY [--grader-base-url URL] --fetch
python -m evals.mind2web check-grader --grader-dir G --grader-python PY [--grader-base-url URL] --fetch   # one tiny trajectory, about $0.002: proves the grader model and key work first
python -m evals.mind2web freeze --dataset Online_Mind2Web.json                    # free; only to remake the list
```

`run` starts a fresh headless Chromium per task (`operon run --url <site> --mode auto --headless`), sets every model setting explicitly
(never inherited), stops between tasks once spent reaches the cap, and writes the official v2 trajectory (`result.json` plus one
screenshot per step; actions only from what ran). `grade` needs `OPENAI_API_KEY` (the launcher puts it into the grader's `--api_key` inside the grader's own process, never on its
command line), clears any score in the report first, grades each task against the frozen task text (not the run's own), asks a task
with no label again on its own, marks a task with no screenshot or no label as failed, and rewrites the report with `graded: true`.
`--gemini-base-url` and `--grader-base-url` (empty = the provider's own) are the only way to point the task runs or the grader at another endpoint; the shell's `GEMINI_API_BASE_URL`, `OPENAI_BASE_URL` and friends are ignored. A plain `http://` URL is refused unless its host is loopback, and a non-default endpoint is written to the report (`gemini_base_url`, `grader_base_url`; null = default).
Free tests: `tests/evals/test_mind2web.py`; end to end with the real grader and fakes for both models:
`tests/browser_e2e/test_mind2web_e2e.py` (`-m browser_e2e`).

## WebGames (KAN-483)

`evals/webgames.py`: Operon on the 52 fixed puzzles of `evals/webgames_tasks.json`, made by `freeze` from upstream
convergence-ai/webgames (Apache-2.0, arXiv:2502.18356). Each puzzle is a browser game that shows a password only when
solved. A task passes only when the password is in the model's final answer, upstream's own rule, so there is no AI
grader. The robo-check puzzle is left out: it needs Google's reCAPTCHA service, and Operon does not solve CAPTCHAs.
`fetch` builds the puzzle page from upstream's npm code, in a job with no model key; the paid job only serves the
built page.

- No videos and no screenshots are published or uploaded to the dashboard: a solved page shows its password.
- The workflow artifact `webgames-run` (the whole run folders, kept 14 days) is evidence only. It does show solved pages,
  so it is never imported; upstream's public repository already lists the passwords.
- The dashboard imports `webgames-report` only (Environment "WebGames"; score is solved or not).
- Cost is not measured yet. The first run should be 5 puzzles with a low cap, asked for by cell:
  "Gemini · WebGames · 5 tasks · once, about $X". Every run needs Vickey's OK.

## Free evaluation (KAN-245, $0)

The nightly free scorecard and better/worse line, replays, and OSWorld replays on a free desktop.

```
python -m evals --scorecard free-scorecard.json          # scripted scenarios + replays -> scorecard (ci.yml Scripted evals uploads it)
python -m evals.scorecard compare --tonight A --last B --merges M --out free-score.json   # prints the 'Free score: ...' line
python -m evals.dashboard import-scorecard <dir>         # dashboard-data.yml saves it to free_scores (grant is automatic)
python -m evals.replay check | stamp | play REC --osworld-url URL --json   # 'matches up to step N of M', model-view notes
python -m evals.osworld_free --probe | --operon-python PY  # osworld-free.yml; manual run (probe_only off replays) and a PR probe, no nightly schedule
```

See docs/osworld-free.md. Recordings of OSWorld tasks come from paid Gemini OSWorld runs (`save_recordings` in `evals/osworld.py`).
