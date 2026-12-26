# Benchmarks and eval tools

Benchmarks cost real credits: run only when asked. Paid runs are public benchmarks only (KAN-184): **OSWorld**
(`evals/osworld.py`, workflow `osworld-bench.yml`), **Online-Mind2Web** (`evals/mind2web.py`, `mind2web.yml`: 25 fixed web tasks, graded by its official grader on GPT-6 Luna, which needs `OPENAI_API_KEY`), **WebArena-Verified** (`evals/webarena.py`, `webarena.yml`: 25 fixed tasks on one site, the shop admin, graded by its official checker, no grader key), **WebGames** (`evals/webgames.py`, `webgames.yml`: 52 fixed browser puzzles, see below) and **ScreenSpot grounding** (`evals/grounding.py`, `grounding.yml`),
all five on Gemini (gemini-3.6-flash) by default (runs since 2026-10-08 saved as Gemini 3.5 Flash were most likely 3.6 Flash and their saved costs are about twice too high; saved scores and costs are left alone, KAN-510); **OSWorld 2.0** (`evals/osworld_v2.py`, `osworld-v2-bench.yml`, by hand only) runs on the same Google Cloud VM; **Windows Agent Arena** (`evals/waa.py`) runs on the same Google Cloud VM, started by hand only (`waa-bench.yml`; no batch cell or dashboard import yet). The **OSWorld full list** (`evals/osworld_full.py`, `osworld-full-bench.yml`) is started by hand only. OSWorld can also run Claude Sonnet 5.5, Opus 5.5 and Fable 5.2 and GPT computer use, GPT-6.2 Sol and GPT-6.3 Astra (`--model`), and Gemini 3.8 Flash or Gemini 4 Carbon (`--gemini-model`, recorded in the report's model id). Operon's own suites (browser, desktop, hybrid) no longer run on paid runs. What `osworld.py` and `waa.py` share (the model settings every runner passes to `operon run`, one task, the flags, the cost cap and report loop) is in `evals/bench_runner.py` (KAN-403). The free
checks ($0: offline evals, replay, browser/desktop/windows e2e, unit tests) are unchanged.
The one exception to "public benchmarks only" is the **sanity test** (Vickey, 2026-12-24, KAN-526): five tiny tasks of our
own (`evals/sanity.py`), run with Gemini, claude-sonnet-5-5 and gpt-6.2-sol on a free GitHub runner and checked by plain
code. It is a stop sign before a paid benchmark, not a score: never on the dashboard or leaderboard, never compared with
OSWorld numbers. It counts as that day's one paid run and needs Vickey's OK and Approve each time.

```
# Name runs by cell when asking Vickey: "Gemini · OSWorld · 25 tasks · once, about $X" or "Gemini · Grounding · zoom · about $X".
# Stops once a run has spent its cost cap ($MAX_RUN_COST_USD / --max-cost-usd; 0 = no cap). The cap is checked between
# tasks, so a run can overshoot it by one task's spend (Claude/GPT: about $0.12-0.24 a task; use cap=6 for 25 tasks on the default tier). The top tiers (claude-fable-5-2 and gpt-6.3-astra, $8/$40 per million in/out) cost about 10.7x gemini-3.6-flash per token until 2026-12-31 ($0.75/$3.75) and 5.3x from 2027 ($1.50/$7.50), claude-opus-5-5 and gemini-4-carbon ($4/$20) both cost about 5.3x until 2026-12-31 and 2.7x from 2027: set the cap from the price (estimated from per-token prices in `models.yaml`, not measured).
# OSWorld-Verified subset (25 fixed tasks, scored by OSWorld; needs the Linux VM, docs/osworld-runner.md):
.venv\Scripts\python -m evals.osworld [--limit 5] [--only <task id prefix>] [--max-cost-usd 3] [--model claude-sonnet-5-5|claude-opus-5-5|claude-fable-5-2|openai-computer-use|gpt-6.2-sol|gpt-6.3-astra | --gemini-model gemini-3.6-flash|gemini-3.8-flash|gemini-4-carbon] [--list]
# A task that errors is recorded (status/stop_reason/error per result) and the run goes on; --job-minutes prints the CI job timeout for the chosen tasks (30 + 35 min a task).
# --done-check on (default off; batch word `donecheck`) sets OPERON_DONE_CHECK (KAN-208): one independent check of the model's done; each task result carries done_checks (checked/accepted/rejected/error, plus proof_notes when OPERON_DONE_PROOF is on).
# --hybrid on (default off; batch word `hybrid`, workflow input hybrid) sets OPERON_TOOLS=all and OPERON_STRUCTURE=on (KAN-276): screen structure, file and shell tools on the task VM, http_get from the runner, file paths allowed under /home, /tmp and ~ (the file guard would otherwise stop the task). Gemini only for now (refused with --model/model=). Needs KAN-273 merged; without it every task would fail Operon's environment check, so the run stops before any task VM boots. Off sets both to off.
# --running-plan on (default off; batch word `running_plan`, workflow input running_plan) sets OPERON_RUNNING_PLAN=on (KAN-516).
# --planner claude-sonnet-5-5|claude-opus-5-5|claude-fable-5-2 (default none; batch word `planner=<id>`, workflow input planner) sets OPERON_SUBTASK_PLANNER=on and OPERON_SUBTASK_PLANNER_MODEL (KAN-516): needs ANTHROPIC_API_KEY and spends Anthropic credits (need Vickey's cost OK); not with --running-plan on; no recordings for either.
# --model (empty = Gemini) runs Claude or GPT through the KAN-168 model adapter (OPERON_DESKTOP_BACKEND=model); they spend Anthropic/OpenAI credits: need Vickey's cost OK (about $3-6 per 25 tasks per model). Batch cell: osworld model=<profile>

# Windows Agent Arena subset (KAN-184; 25 fixed tasks in evals/waa_subset.json, scored by WAA's own evaluator):
.venv\Scripts\python -m evals.waa --list    # free
.venv\Scripts\python -m evals.waa --waa-repo <WindowsAgentArena checkout> [--emulator-ip 20.20.20.21] [--limit 5] [--only <id prefix>] [--max-cost-usd 8] [--model <profile> | --gemini-model <model>] [--done-check on]
# Runs in WAA's client container Python (3.9, no Operon import); drives `operon run --desktop --env waa` (OPERON_WAA_URL) on a running WAA Windows VM (needs KVM).
# Runs on operon-osworld through waa-bench.yml (KAN-511): task=build-image once (builds WAA's Windows golden image from
# Microsoft's evaluation ISO, pinned with its size and sha256 in scripts/waa-vm/waa.sh; VM time only), then task=run with
# limit/only/max_cost_usd/max_steps/model/gemini_model/done_check. scripts/waa-vm/waa.sh boots a copy of the golden image in WAA's
# container (4 cores, 8 GB) and runs evals.waa inside it, with Operon installed there by uv. Every run needs Vickey's OK.
# Vision only (no --hybrid, --videos or --recordings yet). Report artifact: waa-report.
# Name cells like "Gemini · Windows Agent Arena · 25 tasks · once, about $X"; plan estimate $3 to $5 per 25 tasks on Gemini (not measured).

# Sanity test (KAN-526; workflow sanity.yml, by hand: model = all|gemini|claude|gpt, max_cost_usd default 1, 0.25 to 2, shared
# by the three models; a task is not stopped midway, so a run can end a little over it, by at most one task). Name it "Gemini, Claude and GPT · sanity · 5 tasks · once, about $X". Tasks: typing, button, cell,
# scroll, rename. The table says for each failure: looks like the setup, looks like the model, or not clear.
# Each task cut off (time limit, or its run still going) adds 0.25 to the counted spend at once, also for that model's
# later tasks; a killed or incomplete run or uncounted calls add 0.25 once for that model. The table's total stays the
# recorded cost and says the real cost may be higher.
# A model whose every task broke down fails its step (KAN-515, evals.failure_cause.no_score); the other models still run.
# A paid run cannot be re-run (it would spend a new cap): start a new one. A dry run can be re-run.
.venv\Scripts\python -m evals.sanity --list    # free
# Its free check (ten scripted cases on the real desktop; workflow sanity-free.yml, needs KVM and Docker):
#   python -m evals.sanity_free --osworld-repo <OSWorld> --operon-python <Operon's python> [--only <task>]

# WebArena-Verified, shop admin site only (KAN-496; 25 fixed tasks in evals/webarena_tasks.json, official checker, $0 to grade):
.venv\Scripts\python -m evals.webarena run --list    # free
.venv\Scripts\python -m evals.webarena run --checker-python <venv with evals/webarena_checker_requirements.txt>/bin/python [--limit 5] [--only <task number>] [--max-cost-usd 3] [--model <profile> | --gemini-model <model>]
# Needs Docker (a fresh copy of the site per task). Name it "Gemini · WebArena · 25 tasks · once, about $X". One site only:
# compares only roughly with published scores over all 812 tasks. A crash, a refused key, a site or a recording problem
# leaves a task ungraded (not failed); two site, crash, API or machine failures in a row stop the run. A run with no
# verdict at all exits 1.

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
#       osworld [limit=<0..25>] [only=<task id prefix>] [steps=<1..200>] [model=<profile above>|gemini-3.8-flash|gemini-4-carbon] [donecheck] [hybrid] [running_plan | planner=<claude id>] [cap=<USD>]   (default branch, own VM; no pr=/ref=)
#       webarena [limit=<0..25>] [only=<task number>] [steps=<1..200>] [model=<as osworld>] [cap=<USD>]   (WebArena-Verified shop admin, default branch only, graded by its official checker; default cap 3)
#       mind2web [limit=<0..25>] [only=<task id prefix>] [steps=<1..200>] [model=<as osworld>] [cap=<USD>]   (Online-Mind2Web, default branch only, graded by its official grader; needs OPENAI_API_KEY in paid-runs; default cap 4)
#       webgames [limit=<0..52>] [only=<task id prefix>] [steps=<1..200>] [model=<as osworld>] [cap=<USD>]   (WebGames puzzles, default branch only, no grader; default cap 2)
#   Own-suite words (browser, desktop, hybrid, core, smoke, ...) are refused, with a KAN-184 message (hybrid on an osworld line is its switch, KAN-276). model= is for osworld, mind2web, webarena and webgames cells only.
#   OSWorld by hand: Actions > Run OSWorld test tasks (own VM) > Run workflow (osworld-bench.yml).
#   OSWorld 2.0 and Windows Agent Arena have their own: osworld-v2-bench.yml and waa-bench.yml (KAN-511).
#   One part of the OSWorld full list: osworld-full-bench.yml (KAN-524).
# Record and replay (KAN-167, evals/replay.py): --keep-screens also writes <report>/recordings/<task>.json for each
# thin-harness run (Gemini's answers + the actions Operon ran). Copy one into evals/recordings/ and every PR
# replays it through the real loop for $0 (tests/evals/test_replay.py); a changed action fails with the step.
#   python -m evals.replay check [evals/recordings/*.json]
# Gemini runs only (Claude/GPT refused); hybrid replays via the desktop path. Scripted desktop/hybrid recordings ($0, KAN-178): python -m evals.scripted_recordings [--check]
# Model keys `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` and the runner token `RUNNER_ADMIN_TOKEN` (OSWorld start-vm only; it removes leftover runners and mints the one-job runner, KAN-289) are secrets of the `paid-runs` GitHub Environment (every job
# using them waits for Vickey's Approve, KAN-282; callers pass them by name, the values come from the environment).
# `HF_TOKEN` is there too: a read-only Hugging Face token for the gated OSWorld 2.0 tasks, used by osworld-v2-tasks.yml, which costs $0 but also waits for Approve, and by the download step of an osworld-v2 run. Repo secrets: DATABASE_URL, BLOB_READ_WRITE_TOKEN, SLACK_WEBHOOK_URL, VERCEL_DEPLOY_HOOK_URL (daily site publish, KAN-382),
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
# --blob) runs the dry run at its end, leaving the runs it just wrote alone; the committed-reports backfill, a by-hand import with
# screens unticked and a local import without --blob-cleanup run none. It deletes only while the repository variable OPERON_BLOB_AUTO_CLEANUP is "on" (then never when over 10%
# and 50 files are unlinked). A re-import that uploads nothing for a task keeps that task's stored links.
```

## OSWorld full list (KAN-524)

`evals/osworld_full.py`: OSWorld's own `test_nogdrive.json` list (360 tasks, no Google Drive), run in parts beside the
25-task `evals.osworld`, which it does not change. The list (`evals/osworld_full.json`) is pinned to one OSWorld commit;
a run refuses another checkout. `run` costs credits and needs Vickey's OK. Rough estimate, not measured on this list:
at the about $0.06 a task of `docs/osworld-runner.md` (Gemini, until 2026-12-31; twice that from 2027), all 360 are about
$22 and a part of 90 about $5.50. One task may take up to 35 minutes at worst (25 of run, 10 for the VM).

```
python -m evals.osworld_full make-list --osworld-repo <OSWorld checkout>     # free; only to remake the list
python -m evals.osworld_full run --osworld-repo <checkout> --part 1/4 --max-cost-usd 8 [--max-minutes 330] [--resume <report.json> ...] [--videos]
python -m evals.osworld_full run --part 1/4 --list [--resume <report.json> ...] [--gemini-model <model>]   # free: the tasks still without a score
python -m evals.osworld_full merge part1.json part2.json ... [--out full.json]   # free
```

- From GitHub: `osworld-full-bench.yml`, one part per run, by hand (`docs/osworld-runner.md`).
- `--part k/n` is `tasks[k-1::n]`; groups and domains are balanced when `n` divides 24.
- `--resume` skips tasks with a score in a report of the same benchmark, model, done check, step limit, task timeout,
  list and OSWorld commit. A score (`is_score`, also used by `merge` and the dashboard flag) is a passed, failed or
  timed_out row whose task did not break down (`broke_down`, "A run with no score" below; a pass always counts); other
  rows run again. The cost cap covers only the new run's spend.
- A model's own give-up is passed to OSWorld's evaluator as "FAIL" (an infeasible task scores 1 only then); the 25 do not.
  Full runs set `OPERON_GIVE_UP_LINE=on`; every other benchmark sets it off.
- Groups: ordinary 270, proxy 49 (run without OSWorld's proxy, so read their line apart), infeasible 26, thunderbird 15.
- Only `merge` with a score for all 360 prints a full score. The merged file is not imported by the dashboard (the parts
  carry the cost); parts import as their own "OSWorld full" environment, flagged as partial.

## Run videos (KAN-185)

Every OSWorld (25 tasks, not the full list), Mind2Web and WebArena workflow run makes one short captioned MP4 per task (`--videos` on
`evals.live_bench`, `evals.osworld`, `evals.mind2web` and `evals.webarena`; WebGames makes none, because a solved page shows its password): the screenshots a run already saved, stitched by
`evals/run_video.py` with the task and "Step N/M: action" as captions and the verdict on the held
last frame (a Mind2Web or WebArena video is named `<task>-ran.mp4` and shows the run's status, not its score). $0: no model calls. Held-out season tasks never get a video. Try one by hand:
`python -m evals.run_video --run .var/runs/<run_id> --out run.mp4` (or `--all .var/runs --out-dir videos`).
With `ffmpeg` on PATH the file is H.264 (plays in browsers, Windows, Loom); without it, mp4v.

- Workflow artifact `run-videos-<cell suffix>` (`run-videos-osworld`, `run-videos-mind2web`, `run-videos-webarena`, or `run-videos-osworld-cell2` in a batch), kept 14 days.
- GitHub prerelease `videos-<bench|osworld>-<run id>-<attempt>` (job "Keep the run videos"), kept
  forever, asset names prefixed by the artifact name. A Mind2Web or WebArena run started by hand from its
  own workflow makes no prerelease, so its videos last 14 days.
- Loom, by hand: ask Claude to download the release asset and upload it with the Atlassian
  connector (`createLoomObjectUpload`, then `publishLoomObject`) into the Loom folder "Operon
  benchmarks". Loom Starter holds 25 videos, so put up the failures and one success, and remove
  Loom copies older than about two weeks.
- Captions include the text Operon typed, and release assets are permanent and as visible as the
  repo, so benchmark tasks must only ever use fake data.

## Failure causes (KAN-175)

Every non-passing live-bench and OSWorld result carries `failure_cause` (one of `RunFailureCause`: the loop causes plus bench-only `timeout`, `bench_error`, `wrong_result`) and `error` (the text behind it); summaries add `by_cause`, and the live-bench report prints `failures by cause`. Old reports lack these keys: read with `.get`. The grader screenshot is the highest `step_N` `after.png` (else `before.png`), never picked by mtime (`evals/failure_cause.py`).

## Run against the last good run (KAN-258)

The dashboard import stores each OSWorld, OSWorld full, OSWorld 2.0, Mind2Web, WebArena, WebGames and grounding run with its commit (`git_sha`), model and score in `bench_runs`, and
`add_change` puts `summary.change` (OSWorld: paired change and the tasks that flipped; grounding: accuracy change vs the last
unflagged run over the same samples) in it. A run that fell by the drop threshold (8 points OSWorld, OSWorld 2.0, Mind2Web, WebArena and WebGames, 5 OSWorld full and grounding; an OSWorld full report is compared only when it holds all 360 scores; OSWorld 2.0 needs at least two tasks' worth of points; `--drop-points` or
`OPERON_BENCH_DROP_POINTS`, 0 turns it off) gets `summary.drop`, a line in the /bench comment and a Slack alert through `--alert`.

**A run with no score (KAN-515).** A task broke down when it did not pass and it ended in an error of the run or the
site, or for a reason that is not the model's (API, machine, crash; `evals/failure_cause.py`). An empty or unusable model
reply, a wrong result or a give-up is a real result, and so is a time limit reached after the run began. In OSWorld,
OSWorld full, OSWorld 2.0, WAA, Mind2Web, WebArena and WebGames, an `operon run` that exits non-zero before its saved state shows an end (no
state, `pending` or `running`), or reaches its time limit before its first step (no state or `pending`), is an error.
A task stopped at its cost cap is not. A run that stopped for a person (`operon run` cancels it, with no terminal to ask)
is `needs_user`, a real result, and so is a score above 0 unless the task's status is an error. OSWorld 2.0's public rows
drop the failure detail, so their `failure_cause` is settled before it is dropped.

When every task broke down, or there are no results, the OSWorld, OSWorld full, OSWorld 2.0, WAA, Mind2Web, WebArena, WebGames and grounding
runners print an `::error::` line and exit 1 (grounding: every sample is `error`; this wins over the cost cap's exit 3). In grounding every failed call counts as an error, an empty model reply too.
WebArena also exits 1 when no task got a verdict for another reason (a lost network log, a checker crash), and says so.
The free replay (`evals.osworld_free`) exits 1 when every recording ended in an error. The report is saved first.
`mind2web grade` then leaves the report ungraded and calls no grader. The dashboard flags the run "no score", with no
pass rate, and keeps its spend.

Grounding runs imported before KAN-258 have no `per_set` or `zoom_mode` in their config, so they never match a later run's samples. The first grounding run after that change shows "First run" (no change line) until the old runs are re-imported.

## Online-Mind2Web subset (KAN-263)

`evals/mind2web.py`: Operon on 25 fixed live-web tasks of Online-Mind2Web (7 easy, 12 medium, 6 hard, `evals/mind2web_tasks.json`,
made by `freeze` from the official dataset revision named in the file; CC-BY-4.0, attribution in the file), scored by the OFFICIAL
WebJudge grader, not by Operon. The grader is not vendored: `--fetch` downloads it at one upstream commit and checks every file's sha256
(a mismatch aborts before grading). It needs its own Python 3.12 with its packages installed from `evals/mind2web_grader_requirements.txt` (every dependency pinned and hash-checked: `uv pip install --require-hashes -r`; `--grader-python`).
Default grader model `gpt-6-luna` (`--grader-model`); it costs OpenAI credits, as does the agent model. Both are paid: only with Vickey's OK.
GPT-6 refuses two settings the official code sends, so for a `gpt-6*` grader the launcher changes them in memory: `max_completion_tokens`
25,000 (thinking counts against it) in place of `max_tokens` 512, and no `temperature`. An empty, cut-off or filtered answer to any of its calls leaves the task without a label (upstream would score such a
verdict as a failure, and such an answer about one screenshot as 0 for that screenshot). Prompts and
scoring stay the official ones, and the report's `grader.call_change` names these changes (KAN-508). How long GPT-6 Luna takes is not measured yet,
and all grading shares 20 minutes (`GRADE_BUDGET_S`). Before starting all 25, read how long the grade job's step that runs the grader took on a 5-task
run (only Actions shows it) and scale it by screenshots, not tasks: the first five tasks are all easy, and the grader makes one call per screenshot plus two.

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
  so it is never imported; upstream's public repository already lists the passwords. `webgames-site` (the built page, kept
  1 day, for the next job) holds upstream's task file with every password too.
- The dashboard imports `webgames-report` only (Environment "WebGames"; score is solved or not).
- A paid run cannot be re-run, nor can a WebGames cell of a batch (it would spend a new cap): start a new one. A dry run can.
- Its cost record is the same as Mind2Web's and WebArena's (KAN-521, "Cost records" below): `usage` per puzzle, `prices`
  in the report, and a puzzle cut off by Ctrl+C keeps a row with what it spent, outside every count, rate and mean.
- Cost is not measured yet. The first run should be 5 puzzles with a low cap, asked for by cell:
  "Gemini · WebGames · 5 tasks · once, about $X". Every run needs Vickey's OK.

## OSWorld 2.0 tasks (KAN-497)

The first step toward OSWorld 2.0 (release `osworld-v2.1`): a free check of which of its 82 "offline" tasks we can run at
first. Run it by hand: Actions > "List the OSWorld 2.0 tasks we can run (free)" (`osworld-v2-tasks.yml`). It costs $0 and
calls no model, but it waits for Vickey's Approve because `HF_TOKEN` is a `paid-runs` secret. The token's account must have
accepted access to both gated datasets (`xlangai/osworld_v2_tasks`, `xlangai/osworld_v2_assets_gated`), and a
fine-grained token also needs the permission to read public gated repositories.

The task files are secret and our logs are public, so it prints only task numbers, counts and fixed reason words
(website, gitlab, moodle, google, ai_model, windows, phases, machine, ports, unclear, and under `unclear` a count for
each fixed reason it could not be sure, such as "unusual task class", "network call", "starts a program" (the task
file itself starts a program or browser on the host) or "could not be read" (a file too big or deeply nested to read,
or one the check failed on; the run goes on to the next task). It never runs task code. The five tasks to
start with are picked by a rule written before anyone read a task (see `evals/osworld_v2_tasks.py`). Keep it that way: never
print task text, file names or error messages from the datasets.

**Running the tasks** (`evals/osworld_v2.py`, costs credits, needs Vickey's OK for the run and cost): Actions > Run
OSWorld 2.0 test tasks (own VM) (`osworld-v2-bench.yml`), started by hand only, two Approve clicks. It runs the tasks in
`evals/osworld_v2_subset.json` (the first five of the 17 runnable tasks, picked by the rule above; with no task to run it
stops before the VM starts). The workflow downloads in one step (`--fetch`, the only step with `HF_TOKEN`) and runs in another (the model
keys; it refuses to start with `HF_TOKEN` set), then deletes the files (`--cleanup`). Each task stops at
`max_task_cost_usd` (default $2) and a task starts only while `max_cost_usd` can still cover it (the default $2 covers
one task). Step cap 150. The report holds task numbers, scores, costs, step counts, seconds and fixed words only
(for an error also its exception type; a run in which every task broke down is marked failed); a pass is a score of 1.0 and
partial scores are kept. The dashboard shows it as its own "OSWorld 2.0" benchmark.

`--demo` is free: one made-up task of ours through the same loader, desktop, evaluator and Operon loop with scripted
answers. The free job `probe-v2` in `osworld-free.yml` runs it; it exits non-zero and prints its private log when it
does not pass.

What it cannot see: the rules narrow the gap but do not close it. They are written for hash-pinned benchmark files,
not hostile code. A library that is not on the check's lists, or a value handed from place to place, is not seen, and
not every network call is checked. "Can run" is a shortlist that a real run has to confirm.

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

## Cost records (KAN-521)

The Cost tab's per-model spend and cache chart read a run's summary (`by_model`, the token sums, `unpriced_calls`);
the tasks' `usage` and `run_costs` are not shown yet. A number that is not known is null or flagged, never a silent 0.
Known gap: a done check or start plan whose request failed after it was sent is not counted (KAN-443), nor is a
failed or blocked Gemini request that raises.

- **Per task.** Every OSWorld, OSWorld 2.0, WAA, Mind2Web, WebArena, WebGames and sanity test (never imported) result has `usage` (`bench_runner.run_usage`:
  calls, tokens, USD, `by_model`, `by_kind`; `calls` counts billed model requests, not usage files (a step's zoom turns and
  retries share one file, which holds their `request_count`; a file without it counts 1 and once in `calls_without_count`, so `calls` is then a floor); thinking is apart from `output_tokens`; `cost_usd` is null when no call has a price), and each report has `prices`
  (list prices per million tokens of the models called, on the run's start date, from `evals/model_prices.json`,
  generated from `models.yaml`). The grader's own cost stays unknown.
- **In the database** (not WAA, which has no import): `bench_task_results.usage` and its token columns (output includes
  thinking); `bench_runs.summary` sums, `by_model`, `by_kind`, `unpriced_calls`, `calls_without_tokens`, `calls_without_count`, `tasks_without_usage`
  and `prices` (grounding too, from its report's `summary.usage`). A task cut off by Ctrl+C leaves a row with what it
  spent (it is also left out of the pass rate, on every one of these benchmarks, WebGames included, and the OSWorld full list); a killed process leaves none (a cancelled workflow most likely kills it, not checked).
- **Per workflow run**, report or not (except the sanity test, which `dashboard-data.yml` does not follow): table `run_costs` (`python -m evals.dashboard import-run-cost run.json jobs.json`,
  a step of `dashboard-data.yml`): jobs and their times, the benchmark VM's seconds and estimated cost at its list price
  (`evals/run_costs.py`, not checked against a bill), GitHub runner seconds, the imported reports' model cost and
  `model_cost_gaps` (why that sum may be too low; empty when nothing is known to be missing).
  The VM's time is found by the job names "Start/Stop the Google Cloud VM" and the steps "Start the VM" / "Stop the VM".

## Lessons

Mistakes already made in benchmarks, replays, the dashboard and its import (`evals/`, `dashboard/`). The rules for adding a line are in the root `CLAUDE.md`, "Lessons".

- Run-cost readers counted a step with no usage file as $0 -> report missing usage as a gap; readers of run files accept null fields (KAN-177, #358).
- A new report type (OSWorld) was imported without what the dashboard's readers need (Evals filter, own cell per experiment arm, partial flag, outcome counters), found by Codex -> when a new run type is imported, check every reader of `bench_runs`: the Results rows, the Compare models grouping, flags, the How runs end chart (KAN-287, #401).
- The replay check compared a fixed list of action fields and missed the held keys added in KAN-292, so a shift-click turning into a plain click replayed as "the same" -> every `AgentAction` field is compared by `evals/replay.py` or named there as not compared (KAN-313, #427) [guarded: `tests/evals/test_replay.py::test_every_action_field_is_compared_or_named_as_not_compared`].
- The OSWorld hybrid switch passed `OPERON_TOOLS=all` with a Claude or GPT `--model`, whose adapter declares no tools or structure, so a "hybrid" run would have measured vision-only under the hybrid label (verifier, KAN-276, #471) -> a run setting that only one model backend honours is refused for the others in the runner, the batch parser and the workflow [guarded: `tests/evals/test_osworld_model.py::test_hybrid_with_a_registry_model_is_refused_before_the_check_and_any_vm`, `tests/evals/test_bench_batch.py::test_hybrid_with_a_registry_model_is_refused`].
- The OSWorld hybrid switch turned the file tools on, but the file guard waits for a person on a path the task does not name and auto mode never answers it, so the first file call would have ended every hybrid task (Fable, KAN-276, #471) -> when a benchmark turns a tool on, prove with a $0 check that no gate it meets waits for a person (hybrid sets `OPERON_ALLOWED_FILE_ROOTS` to `/home`, `/tmp` and `~`) [guarded: `tests/evals/test_osworld_model.py::test_a_hybrid_run_lets_the_file_tools_reach_the_task_vms_files`].
- An OSWorld import dropped every commit to hide a branch commit that was not measured -> record the commit the run checked out in the report and import that (KAN-306, #497) [guarded: `tests/evals/test_dashboard.py::test_an_osworld_run_records_the_commit_its_report_names`, `::test_an_osworld_report_with_no_commit_records_none`].
- The OSWorld runner imported Operon to read the model id, but it runs in OSWorld's own Python with no Operon, so the first save would have crashed and lost the paid report (Codex on #497) -> evals/osworld.py asks the --operon-python interpreter, once, and records None when it cannot say (KAN-306) [guarded: `tests/evals/test_osworld_model.py::test_main_never_imports_operon_settings_in_its_own_process`].
- OSWorld's docker desktop booted on GitHub's free runner but its screenshot port never answered, because the runner does not load the NAT modules and the container fell back to usermode networking (runs 49651706600, 49655959398) -> load `ip_tables` and `iptable_nat` before starting the container, and keep the container's log when a boot fails (KAN-249, #498) [drift check: `tests/evals/test_osworld_free.py::test_the_probe_loads_the_nat_modules_before_it_boots_the_desktop`].
- `compare()` averaged per-call sizes and time per step unweighted while `build()` weighted them, so a real regression could read as better (Codex on #498) -> a comparison uses the same weighting as the number it compares (KAN-247, #498) [guarded: `tests/evals/test_scorecard.py::test_compare_size_averages_are_weighted_by_model_calls`, `::test_compare_time_per_step_is_weighted_by_steps`].
- The model-view tool fingerprint used Gemini's declarations for every backend, so a Claude or GPT tool change went unseen, and the Gemini list lacked give_up, the structure tools and the extra prompt notes (Codex on #498) -> fingerprint the list each backend really sends (null when it cannot be built offline), build the Gemini list the way the backend does, and read the answer format from the run's own loop key only, so a browser `model` backend cannot turn a desktop Gemini run into Claude (KAN-250, #498) [guarded: `tests/evals/test_replay_models.py::test_the_tool_fingerprint_is_the_list_each_backend_sends`, `tests/evals/test_replay.py::test_a_change_to_the_give_up_schema_shows_up`, `::test_turning_structure_on_shows_up`, `::test_a_desktop_gemini_run_is_not_a_model_run_when_only_the_browser_backend_is_model`].
- A free replay of a done-check run would have rebuilt the real done checker and made paid Gemini calls, because the recording holds only the computer-use answers (Codex on #498) -> a recording is refused when a setting turns on a model call it does not capture (the done check and the planner) (KAN-249, #498) [guarded: `tests/evals/test_replay.py::test_replay_refuses_a_recording_that_would_make_a_paid_call_before_any_client_is_built`, `::test_record_refuses_a_run_with_the_done_check_on`, `tests/evals/test_osworld_model.py::test_save_recordings_skips_a_done_check_run`].
- `operon_env` set every model id but still inherited the model registry and the model endpoints, so a hand-started OSWorld, WAA or grounding run (and Mind2Web, for the Gemini endpoint) could send its key elsewhere or read another registry under the default label (Fable on #521) -> a runner sets the model ids, the registry file and the Gemini, Anthropic and OpenAI endpoints for its child processes (grounding, which builds its client in-process, passes the Gemini endpoint to it), never only the model ids; Mind2Web's grader gets its own explicit endpoint (`--grader-base-url`, the shell's `OPENAI_BASE_URL`, org and project names are dropped from its env), a plain `http://` endpoint off loopback, and any endpoint with a login, query, fragment, `;` parameter, encoded `?` or `#`, or whitespace, is refused, and a non-default endpoint is written to the report. Still inherited from the shell, open as KAN-417: Vertex routing (`OPERON_USE_VERTEX` and its project settings); `OPERON_PLANNER` is set to off since KAN-516 (KAN-401) [guarded: `tests/evals/test_osworld_model.py::test_kan_401_the_registry_and_model_endpoints_are_set_not_inherited`, `::test_kan_401_main_gives_the_task_and_the_probe_the_default_endpoints_not_the_shells`, `tests/evals/test_waa.py::test_kan_401_the_task_subprocess_env_ignores_the_shells_model_endpoints`, `tests/evals/test_mind2web.py::test_kan_401_a_shell_openai_endpoint_never_reaches_the_grader`, `::test_kan_401_a_plain_http_endpoint_off_this_machine_is_refused`, `::test_kan_401_the_report_names_a_non_default_endpoint`, `tests/evals/test_sanity.py::test_every_report_names_a_stand_in_endpoint`].
- The KAN-252 rule named an `expected_score` field that no code read, and a new job holding `DATABASE_URL` inherited the workflow's `pull-requests: write`, hidden by an inline zizmor ignore (verifier on #498) -> a rule names only fields the code reads, and a new job gets its own minimal permissions instead of a scanner ignore (KAN-245, #498) [guarded: `tests/evals/test_osworld_free.py::test_expected_score_is_the_baseline_not_the_paid_run_score`] [drift check: `tests/ci/test_pr_gate.py::test_drift_a_free_workflow_grants_no_new_write_permission`].
- Errors from the environment's own server (the OSWorld VM's screenshot 500, a guest agent that did not answer) were labelled `api_error` because their chain held an httpx error -> the OSWorld executor wraps a non-2xx status or network error of its screenshot calls (capture and peek; /execute keeps its own failed-action result), and the remote guest executor wraps a 5xx on any call and every status but 400 on capture, reset, close, live frame and user input (a 401 or 403 from a wrong guest token too), as `EnvironmentUnavailableError` (`GuestUnavailableError` is one); a 4xx on the guest's execute call (the model's action) and `peek_frame`'s non-204/404 statuses still raise httpx errors, and `cause_of_error` checks `EnvironmentUnavailableError` before httpx, giving `environment_error`; a model client's httpx error stays `api_error`. Only the label changed: `evals/osworld.py` and `evals/live_bench.py` still drop `bench_error` whenever a cause is stored (KAN-369) [guarded: `tests/environments/test_osworld.py::test_a_500_from_the_vm_screenshot_is_an_environment_error`, `tests/environments/test_guest_remote.py::test_a_guest_401_or_403_on_capture_is_an_environment_error`, `tests/agent/test_failure_cause.py::test_cause_of_error` rows for `EnvironmentUnavailableError`].
- `--gemini-model` reached only the model-id probe, not the task's own `operon run`, so a paid run would have used the default Gemini under the new model's label (Codex on #504) -> a new run setting is threaded into every `operon_env` call, and its test asserts the task subprocess's env, not only the probe or the report (KAN-361) [drift check: `tests/evals/test_osworld_model.py::test_main_passes_the_gemini_model_asks_for_its_id_and_labels_the_report`].
- The OSWorld workflow passed the Gemini model as a shell variable named `GEMINI_MODEL`, the same name as an Operon setting, so it would have reached every task's `operon run` too, and the new profiles were missing from the dashboard's `PROFILE_NAMES`, so their runs were hidden (verifier, KAN-361, #504) -> a workflow variable that is not meant for Operon carries the benchmark's prefix (`OSWORLD_...`), and a new model profile is added to every reader of `bench_runs` in the same PR [guarded: `tests/evals/test_bench_batch.py::test_osworld_bench_workflow_takes_a_model_and_gates_the_keys`, `tests/evals/test_dashboard_run_plan.py::test_every_osworld_model_profile_is_a_shown_dashboard_profile`].
- An OSWorld run with a non-default Gemini model saved recordings, but the free nightly replay's `expected_score` is the default Gemini's, so another model's recording would have set that baseline (found by the look-alike reviewer, KAN-361, #504) -> save recordings only for the default model [guarded: `tests/evals/test_osworld_model.py::test_recordings_are_saved_only_for_the_default_gemini_model`].
- A batch line with two `model=` words set both a registry model and a Gemini model, an empty `--gemini-model` let an OSWorld task inherit the runner's own `OPERON_DESKTOP_MODEL`, and the runner also passed its own `GEMINI_MODEL`, `OPERON_DONE_CHECK_MODEL` and `OPERON_PLANNER_MODEL` on to tasks, while the price test passed with only one of the two workflow allow-lists, and the start-vm job did not check `gemini_model` against the allow-list before the VM started (Fable on #504) -> a run setting is refused when given twice, always set explicitly (never inherited), and checked before anything that bills (KAN-361, KAN-373) [guarded: `tests/evals/test_bench_batch.py::test_a_line_with_two_model_words_is_refused`, `tests/evals/test_bench_batch.py::test_start_vm_refuses_an_unknown_gemini_model_before_the_vm_starts`, `tests/evals/test_osworld_model.py::test_gemini_model_sets_the_desktop_model_and_nothing_else_does`, `tests/evals/test_osworld_model.py::test_kan_373_every_model_setting_is_set_not_inherited`].
- A bare `'..'` path in the dashboard test file failed the dashboard-folder build guard on ab6b05e -> the dashboard's tests read only files inside `dashboard/` (KAN-261, #502) [guarded: `tests/ci/test_pr_gate.py::test_the_dashboard_build_reads_nothing_outside_its_folder`].
- The dashboard write-statement check was case-sensitive and missed lowercase writes and writes after a URL on the same line, and a `^SELECT` check let "SELECT 1; DELETE ..." through -> match write keywords case-insensitively after stripping real comments only, and refuse any captured query with a write keyword or a `;` (KAN-261, #502) [guarded: `dashboard/tests/api.test.js` "the write-statement check sees lowercase writes and writes after a URL, not commented ones"].
- The Mind2Web grade job, which holds the grader's OpenAI key, built copy paths from task ids in the run report, which a PR's code may write, so a crafted id could plant a package in the grader's folder (verifier on #521) -> a job that reads a paid run's artifact as data never turns a value from it into a path or a command until it matches a fixed list from main (the frozen task ids) or a plain shape (screenshot names `<n>.png` inside the task's folder), and copies no links [guarded: `tests/evals/test_mind2web.py::test_grade_never_copies_a_crafted_id_into_the_grader`, `::test_a_task_id_that_is_not_a_frozen_id_never_becomes_a_path`].
- The Mind2Web wrapper passed the grader a placeholder `--api_key` and the real key only in `OPENAI_API_KEY`, on the claim that upstream prefers the environment; upstream uses the argument as given, so every grade would have been a 401, and the fake grader and fake server accepted any key (Fable on #521) -> check a claim about how third-party code reads a credential against that code at its pinned commit, and make the fake server refuse a request without the real credential [guarded: `tests/evals/test_mind2web.py::test_the_grader_gets_the_key_in_its_own_process_not_on_the_command_line`, `tests/browser_e2e/test_mind2web_e2e.py` (the fake OpenAI server answers 401 to any other key)].
- Review of #521 found the Mind2Web export kept the children after a dialog-stopped batch, read the deeper stop indexes in the wrong order, a dashboard import scored a run whose grader left tasks without a label, kept an earlier attempt's "no label" marker after a regrade, gave two runs in the same second one key, and a second run into the same folder overwrote the first one's trajectories (Codex and Fable on #521) -> each report writes into its own run folder, a reader of the executor's batch fields follows `executor/batch_detail.py`'s layout (outer stop in `batch_failed_index`, deeper ones in `inner_stopped_indexes`), a run with any unlabelled task is cost only, every grading attempt clears the markers of the one before, and a run key carries the run's own id [guarded: `tests/evals/test_mind2web.py::test_nested_dialog_stops_apply_inside_out_at_two_and_three_levels`, `::test_a_regrade_with_a_label_clears_the_earlier_ungraded_marker`, `::test_a_regrade_that_cannot_grade_a_task_clears_its_earlier_no_label_marker`, `tests/evals/test_dashboard.py::test_a_graded_mind2web_report_with_unlabelled_tasks_is_flagged_not_scored`, `::test_two_mind2web_runs_in_the_same_second_get_different_keys`, `tests/evals/test_mind2web.py::test_two_runs_into_one_out_dir_keep_separate_reports_and_trajectories`].
- The Mind2Web action text dropped held keys, so a shift-click read as a plain click to the official grader (Codex on #521) -> every text that describes an action for someone else names its held keys with `holding_phrase` (KAN-263) [guarded: `tests/evals/test_mind2web.py::test_held_keys_are_part_of_a_click_scroll_or_drag_description`].
- A Mind2Web run whose grade job never uploaded a report lost its spend, the grade job's GitHub token sat next to the grader's OpenAI key, the first fallback trusted a `graded` score inside the run's own artifact, which the benchmarked ref writes, and a failed grading published that report unchanged (Fable, the verifier and Codex on #521) -> a fallback that imports a paid run's own artifact imports its spend only and never trusts a score in it, `grade` clears every score in the report on disk before anything can fail and removes a report it cannot clear or that is not a Mind2Web report, the import takes only Mind2Web reports from a Mind2Web artifact, and a token is set only on the step that needs it (KAN-263) [guarded: `tests/evals/test_mind2web.py::test_the_import_keeps_the_spend_of_a_run_that_was_never_graded`, `tests/evals/test_dashboard.py::test_a_report_from_a_mind2web_run_artifact_is_cost_only_even_if_it_says_graded`, `tests/evals/test_mind2web.py::test_only_the_download_step_of_the_grade_job_holds_the_github_token`, `tests/evals/test_mind2web.py::test_a_failed_grading_never_keeps_a_score_the_run_wrote`, `::test_a_report_the_clearing_cannot_handle_never_stays_graded`, `tests/evals/test_dashboard.py::test_only_a_mind2web_report_is_imported_from_a_mind2web_run_artifact`].
- The Mind2Web grader judged the task text in the run's own result.json, a timeout threw away earned labels and left the grader's worker calling OpenAI, retries stopped at a task that always crashed the grader, and the dashboard import lost spend or passed a failed download silently (Codex and Fable on #521) -> grade against the frozen task text, kill the grader's whole process group on a timeout and keep its labels (also when it exits non-zero), retry a missing task alone, and warn or fail on every download or listing error except "nothing matched" (KAN-263) [guarded: `tests/evals/test_mind2web.py::test_the_grader_judges_the_frozen_task_text_not_the_runs`, `::test_a_grader_timeout_keeps_the_labels_it_already_wrote`, `::test_a_grader_timeout_kills_the_workers_it_started`, `::test_the_command_line_grades_through_the_process_group_runner`, `::test_a_task_that_always_crashes_the_grader_does_not_hold_back_the_others`, `::test_a_grader_that_fails_midway_keeps_the_labels_it_wrote`, `::test_the_requested_import_fails_on_a_download_error_but_not_on_a_run_with_no_reports`].
- A cleanup of the eval blob store treated a file as unneeded when no task row linked it, but a re-import that uploaded nothing (a failed upload, a missing screens folder, no `--blob`) rewrote its rows with no links, so the next cleanup would have deleted that run's files (Fable on #532) -> a re-import keeps each stored link its new rows lack (`keep_stored_links`), and the import's automatic delete refuses a mostly unlinked store (KAN-386) [guarded: `tests/evals/test_dashboard_blob_cleanup.py::test_write_report_carries_the_stored_links_into_the_new_rows`, `::test_the_automatic_delete_refuses_a_mostly_unlinked_store`].
- A Postgres session advisory lock was added to keep imports and blob cleanups apart, but Neon's pooled connection string (the one the dashboard README tells you to use) does not keep a session, so the lock could stay held and block imports (Codex on #532) -> never rely on session state (advisory locks, `SET`, temp tables) over `DATABASE_URL`; re-read and re-plan right before a destructive step and refuse when the plan changed (KAN-386) [guarded: `tests/evals/test_dashboard_blob_cleanup.py::test_a_file_re_uploaded_after_the_plan_stops_the_delete`, `::test_a_link_written_after_the_plan_stops_the_delete`].
- Converting `a.red.png` and `a.blue.png` with `with_suffix(".jpg")` gave both `a.jpg`, so one task showed the other's screen (Codex on #532) -> build a derived file name from the whole stem (`f"{stem.name}.jpg"`), never `with_suffix` on a name that may hold dots (KAN-386) [guarded: `tests/evals/test_dashboard_blob_cleanup.py::test_dotted_names_never_share_a_converted_file`].
- Three more #532 slips: the 40-step upload cap ran before the "last 10 steps" slice, so a long timeout uploaded steps 31-40 instead of its last ten; the cleanup cleared an old run's links while the 24 h grace period kept its just re-uploaded files; and a test of the list sha could not fail on the old code (Codex and the verifier on #532) -> slice from the full list, every rule that keeps a file also keeps the link to it, and a new guard test is run once against the code it guards before it is trusted (KAN-386) [guarded: `tests/evals/test_dashboard_blob_cleanup.py::test_a_long_timeout_keeps_its_last_ten_steps_and_a_failure_its_first_forty`, `::test_an_old_run_re_imported_in_the_grace_period_keeps_its_links_and_files`, `::test_the_list_sha_covers_the_links_it_clears`].
- The offline `python -m evals` runner inherited `OPERON_INTENT_CHECK=on` and real Gemini credentials, so a scenario with no scripted checker answer built a real Gemini client and could make paid calls; a failed checker reply that was billed (HTTP 200 with usage, no text) kept no usage; and the checker's prompt showed a structure control's label cut at 80 characters while the trust gate judged the whole label (Codex, KAN-407) -> an offline runner sets every paid-call switch explicitly per scenario (off unless the scenario scripts the answer), never inherits it; a failed call still persists the usage its client recorded; a prompt a model judges risk from carries the full label, never the display cut [guarded: `tests/evals/test_scenarios.py::test_an_offline_scenario_with_no_scripted_checker_never_builds_a_real_intent_checker`, `tests/agent/test_intent_check.py::test_a_failed_reply_that_was_billed_still_keeps_its_usage`, `tests/agent/test_intent_check.py::test_the_checker_sees_the_whole_control_label_not_the_display_cut`].
- Demo GIF, run video and dashboard captions used non-strict needles, so an unreadable stored secret was skipped and could be published -> public captions read needles strictly (`secret_needles(strict=True)`) and leave the text out with one stderr line on a `SecretError`, and a public output checks the stored secrets strictly before calling any helper that reads them (`effective_secret_steps` without `stored=` now reads strictly and raises `SecretError`, as `clean_entries` does since KAN-414; a caller that cannot show an image on that error catches it), so the GIF, video and dashboard screens are withheld as well (KAN-415) [guarded: `tests/evals/test_demo_gif.py::test_an_unreadable_stored_secret_leaves_the_caption_out`, `tests/evals/test_kan103_public_shots.py::test_an_unreadable_stored_secret_withholds_the_gif_and_video_frames`, `tests/evals/test_kan103_public_shots.py::test_an_unreadable_stored_secret_withholds_the_dashboard_screens`, `tests/evals/test_run_video.py::test_an_unreadable_stored_secret_leaves_the_action_captions_out`, `tests/evals/test_dashboard.py::test_result_text_is_left_out_when_a_stored_secret_cannot_be_read`, `tests/evals/test_dashboard.py::test_result_text_is_cleaned_with_shape_rules_when_no_operon_module_is_importable`].
- The rule "a Mind2Web artifact gives only a Mind2Web report" (#521) was not copied for the new benchmark, so a grounding artifact, which a PR's code may write, could have given a scored WebArena row; and an existing HAR folder open to other users was used as it was (Fable on #642) -> a new benchmark's report is never imported from another benchmark's artifact, judged by every folder below the imported one because an artifact keeps its upload folders such as `.var/bench/` (the first fix read only the last folder), and a folder for sign-in data is refused when others can open it (KAN-496) [guarded: `tests/evals/test_dashboard.py::test_a_webarena_report_is_not_imported_from_another_benchmarks_artifact`, `tests/executor/test_browser_har_headers.py::test_an_existing_har_folder_open_to_others_is_refused`].
- A static check of the OSWorld 2.0 tasks followed shared helpers for their reasons but dropped their "cannot tell", so `evaluate_metric(env, metric_name=env.x)` looked runnable, and it knew only two bad ports -> a static check that follows shared helpers carries their unclear mark along with their reasons, and compares ports with the list the desktop really forwards, not with two known examples, and a worked-out port or text joined after the port is unknown (Codex on #640, KAN-497) [guarded: `tests/evals/test_osworld_v2_tasks.py::test_an_open_helper_is_found_from_the_checkout_not_from_a_list`, `::test_every_forwarded_port_and_no_other_is_allowed`, `::test_what_cannot_be_read_surely_is_unclear_and_says_why`].
- That check did not look for a task starting a program or browser on the host, missed `sys.modules` reached by another name and a computed field name on `self`, and read the everyday word "login" anywhere as a Google setup step -> a static check names what the file runs on the host, follows module aliases, and matches a common word only where it has that meaning (KAN-497) [guarded: `tests/evals/test_osworld_v2_tasks.py::test_a_task_we_cannot_be_sure_of_is_left_out`, `::test_an_ordinary_shape_is_not_left_out`].
- The OSWorld 2.0 runner wrote its public report only at the end, left the child session running when the parent was killed, and let a run be sized past the VM's 17-hour limit -> a runner that can be cancelled saves its report (complete false) while it runs, cleanup stops what outlives the parent (session id checked against start time and boot) and removes only the volumes it saw, and a paid job's size is checked against the VM's `max_run_duration` before the VM starts (KAN-497) [guarded: `tests/evals/test_osworld_v2.py::test_a_killed_parent_leaves_a_report_and_cleanup_stops_what_survived`, `tests/ci/test_paid_runs_environment.py::test_an_osworld_v2_run_that_outlasts_the_vm_is_refused_before_it_starts`].
- The dashboard's previous-run lookup began to match on the task list, but the backfill (`fill_changes`) built its run row by hand without `config`, so a backfilled OSWorld 2.0 run always read "First run" -> when a lookup gains a new match key, every caller that builds the lookup's row by hand passes it (KAN-497) [guarded: `tests/evals/test_dashboard.py::test_a_backfilled_osworld_2_run_is_compared_with_its_own_task_list`].
- The OSWorld 2.0 fetch printed an asset folder's name in its "could not be read" message, and the name can come from a gated task file, in a public log -> a message about a file named by private content names the task number, never the path (KAN-497) [guarded: `tests/evals/test_osworld_v2.py::test_a_failing_asset_list_names_the_task_never_the_folder`].
- The first Online-Mind2Web run stopped at the grader check because the official grader sends `max_tokens`, which GPT-6 Luna refuses, and the free end-to-end test passed since its stand-in for OpenAI accepted any setting and was called with a made-up model name (run 51585437490) -> a stand-in for a paid API refuses what the real model refuses, and the free test uses the model the paid run uses (KAN-508) [guarded: `tests/evals/test_mind2web.py::test_the_launcher_sends_gpt_6_only_settings_it_accepts`, `::test_an_empty_or_cut_off_grader_answer_is_never_scored`, `tests/browser_e2e/test_mind2web_e2e.py`].
- The first OSWorld 2.0 run on our VM ended in an error, most likely (not confirmed on the VM) because OSWorld-V2's lock, installed with no extras, brings `opencv-python`, which needs libGL, and GitHub's runner has libGL while nothing in our VM's package list brings it -> a free check of a machine's setup runs on that machine's OS and package list, and a setup loads the code it installed before anything is paid for (KAN-512) [guarded: `tests/evals/test_osworld_v2.py::test_setup_installs_the_pinned_things_and_is_safe_to_repeat`, `::test_setup_stops_before_the_image_when_the_code_does_not_load`, `tests/evals/test_osworld_free.py::test_the_debian_job_loads_osworld_2_with_only_the_vms_packages`].
- The WebGames import kept the rule "a WebGames artifact gives only a WebGames report" but not the other way round, so a grounding artifact, which a PR's code may write, could have given a scored WebGames row -> a new benchmark's import rule goes both ways, through the one helper `from_another_benchmarks_artifact`, and its artifact name joins `ARTIFACT_GIVES` (KAN-483, #651) [guarded: `tests/evals/test_dashboard.py::test_a_webgames_report_is_not_imported_from_another_benchmarks_artifact` and `::test_every_benchmarks_artifact_is_known_to_the_shared_rule`].
- CodeQL failed #651 with three clear-text password alerts because the helper that removes the puzzle passwords was called `mask_passwords`: it reads a call with that word in its name as a password -> name a masking helper after what it returns, and trace an alert's data path before changing or dismissing anything (KAN-483).
- OSWorld 2.0's setup had one download address for ffmpeg (johnvansickle.com), which now and then answers HTTP 415, so trying again could not help while it lasted -> a third-party download a setup needs gets a pinned backup with the same checksum, asked first once the original has failed (a fallback in second place is not asked when the original answers 200 with a web page), a free check takes the backup on every run, and a file uv rebuilds from is changed only when the backup is needed (KAN-525) [guarded: `tests/evals/test_osworld_v2.py::test_setup_adds_the_ffmpeg_backup_after_a_failed_sync_and_restores_the_file`, `::test_setup_leaves_builds_json_alone_when_the_first_sync_works`].
- GitHub answered a grader file download with `503 Backend.max_conn reached` and the one try failed the required browser job twice on 2026-12-25 (runs 51721371603, 51729226925) -> a download from outside tries again on a busy or dropped connection, a few times with short waits, ends a stalled try, stops retrying after an overall time limit, and never downloads again after a hash mismatch; the grader download also never retries a refusal or a bad certificate (curl's `--retry-all-errors`, which the secrets scan needs for a cut-off download, does) [guarded: `tests/evals/test_mind2web.py::test_a_bad_certificate_fails_at_once`, `::test_no_retry_starts_after_the_overall_limit`, `::test_the_limit_covers_all_files_and_still_gives_each_its_first_try`, `tests/evals/test_mind2web.py::test_a_busy_or_dropped_download_is_tried_again`, `::test_a_download_that_stays_busy_raises_its_error_after_four_tries`, `::test_a_refused_download_fails_at_once`, `::test_a_wrong_file_is_refused_and_not_downloaded_again`, `tests/ci/test_ci_speed.py::test_the_gitleaks_download_retries_a_busy_github_and_still_checks_the_hash`].
- A new generated file was not given LF endings in `.gitattributes`, so the byte comparison failed on Windows only -> every file `generated_files()` writes has an `eol=lf` line (KAN-521, #678) [guarded: `tests/models/test_catalog.py::test_every_generated_file_is_checked_out_with_lf_endings`].
- A task cut off mid-run was left out of the report's and the dashboard's counts but still counted as a failure in the stored score range, which reads the rows itself -> when a result row gets a "leave me out" mark, apply it in every reader that turns rows into a rate, and keep the row for cost (KAN-521) [guarded: `tests/evals/test_dashboard.py::test_a_cut_off_task_is_left_out_of_the_stored_score_range`, `tests/evals/test_dashboard_pages.py::test_the_priciest_tasks_leave_a_cut_off_attempt_out_of_passed_but_keep_its_cost`, `tests/evals/test_cost_records.py::test_an_osworld_task_cut_off_mid_run_is_not_counted_in_the_rate`]. OSWorld 2.0 builds those rows itself and rebuilds them through an allow-list, so there the mark, the means, the video name and the replay recording each needed it too (KAN-521). Then Mind2Web and WebArena still counted the row in `tasks`, errors, timeouts and the mean time, and the page would have read the database's text "false" as cut off -> every count, rate and mean in a runner's summary comes from the finished rows (spend and usage from all); for a report that counted otherwise the import redoes only tasks, errors, timed_out, mean_seconds, cost per task, the outcome counts and an ungraded run's `ungraded` list, so `by_*`, and a graded run's rates, stay as the runner wrote them; a mean over no finished task is unknown, not 0; a cut-off row keeps its real step count, left out of average steps; and SQL compares a JSON flag with 'true' [guarded: `tests/evals/test_dashboard.py::test_a_mind2web_task_cut_off_mid_run_is_not_counted_in_the_rate`, `::test_a_webarena_task_cut_off_mid_run_leaves_the_finished_ones_scored`, `::test_a_report_that_counted_a_cut_off_task_is_imported_without_it`, `dashboard/tests/api.test.js`].
- Paid jobs were counted by name, so a job that ran again in a later attempt expected one report and a missing one raised no gap -> count executions, after dropping the copies a re-run lists again (KAN-521) [guarded: `tests/evals/test_cost_records.py::test_a_paid_job_that_ran_again_in_a_later_attempt_expects_its_own_report`].
- The OSWorld full list was merged beside the cost record, which names paid jobs and benchmarks in two lists of its own, so its token columns stayed empty and a lost report raised no gap -> a new paid benchmark is added to `PAID_JOBS` in `evals/run_costs.py` and, if its tasks save `usage`, to `USAGE_MODES` in `evals/dashboard.py` (KAN-521) [guarded: `tests/evals/test_cost_records.py::test_the_paid_job_names_the_gaps_read_are_the_workflows_own` for the workflows it lists, `tests/evals/test_osworld_full.py::test_the_import_counts_each_parts_own_calls_once`].
- A benchmark run in which every task broke down (a refused key, a dead machine) exited 0 and could read as a real 0% -> each runner and the dashboard import use the one rule in `evals/failure_cause.py` (`no_score`): exit 1, or flag "no score", keeping the report and its spend; a `| tee` step needs `set -o pipefail` (KAN-515) [guarded: `tests/evals/test_failure_cause.py::test_a_task_that_broke_down`, `tests/evals/test_osworld_model.py::test_kan_515_the_workflow_step_fails_when_the_runner_does`].
- A fix for one reader of a broken run missed its copies (a saved `pending` or `running` state, a public row whose failure detail was dropped, an `import operon` load check, the free replay) -> judge how an `operon run` ended with `broke_off` and a row without its detail with `judged_cause`, keep every load check on `OPERON_IMPORTS`, and judge a saved state with `run_cause`, since a run `operon run` cancelled for want of a terminal needed a person (KAN-515) [guarded: `tests/evals/test_failure_cause.py::test_kan_515_an_operon_run_that_broke_off`, `tests/evals/test_waa.py::test_kan_515_every_load_check_names_the_same_operon_modules`, `tests/evals/test_failure_cause.py::test_kan_515_a_task_that_stopped_for_a_person_is_the_models_result`].
- A sanity run that never started (operon exited before making a run) was called the model's fault -> judge the model only on a run that reached a final status, everything else is the setup (KAN-526, #669) [guarded: `tests/evals/test_sanity.py::test_an_operon_run_that_makes_no_run_is_the_setup`].
- The sanity test charged a cut-off task's 0.25 only when the next model started, once per model, and its workflow dropped the spend record on a cancel -> charge an unrecorded cost when and as often as it happens, and run a paid job's report steps with `always()` (KAN-526, #669) [guarded: `tests/evals/test_sanity.py::test_each_cut_off_task_is_charged_at_once_and_stops_the_same_model`, `tests/ci/test_paid_runs_environment.py::test_sanity_keeps_its_report_on_a_cancel_and_has_time_for_fifteen_tasks`].
- The first retry of the WebGames source download ran `git fetch` again in the same folder, but a git killed halfway leaves `.git/shallow.lock` there, so the second try always failed on the lock, and the test's fake git kept nothing between tries -> each try of a download that can be killed starts in a fresh folder, and the fake leaves behind what the real tool does (KAN-483, #651) [guarded: `tests/evals/test_webgames.py::test_a_busy_or_dropped_source_download_is_tried_again`].
- Two pytest workers built the WebGames page at the same time, and their two `npx` filled one npm cache, so one failed with `pnpm: not found` (run 51814232469) -> a build that runs `npx` gets an npm cache folder of its own (KAN-483, #651) [guarded: `tests/evals/test_webgames.py::test_fetch_builds_the_folder_and_passes_no_key_to_npm`].
- Each new benchmark got its own import rule, so the older ones were forgotten: a grounding artifact, which a PR's code may write, could still give a scored OSWorld, Mind2Web or plain suite row, and a comment said Mind2Web was covered both ways -> one table, `ARTIFACT_GIVES`, names the only kind of report each artifact may give, judged by the report's shape before `prepare()`, so a known artifact refuses every other kind, and a test holds the table in step with the names the import downloads (KAN-506) [guarded: `tests/evals/test_dashboard.py::test_an_artifact_gives_only_its_own_benchmarks_report` and `::test_every_artifact_the_import_downloads_has_its_own_benchmark`].
