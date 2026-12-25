# Operon eval dashboard

Shows the live benchmark results. Each tab opens with a one-sentence summary built
from the stored runs (a fixed template, no model call, so it updates after every
imported run): on Evals, the latest run's result and what changed since the
configuration's previous run (tasks that started or stopped failing, speed, false
passes), with a "likely cause" for each miss: the judge's or grader's reason, or when a
run has none (model comparisons run without a judge), how the task ended and why the
agent stopped. Below it: number tiles with trends, one trend chart that switches
between pass rate, speed, steps and cost, false
passes, per-task outcomes by configuration (Gemini model, full or thin
harness), why tasks fail, pass rate by category, each task's history across runs
(flaky ones first) and the judge's agreement with hand labels. The Cost tab shows
spend across every environment and suite (flagged, incomplete and partial runs
included, plus grounding evals and judge checks): this month's spend against the
monthly budget (used, left, per-day pace, month-end projection), spend by month,
a running total, spend per run, spend by model per day, cache hit rate, the most
expensive tasks, wasted spend, spend by suite, and each run's spend by model and by
task. Spend is the agent's model calls, the judge and a self-hosted model's GPU
time; months are calendar months in UTC. The Monthly bill tab is what Operon is charged
each month (see [Monthly bill](#monthly-bill)). The Evals tab and the
Leaderboard show Gemini runs, Gemini 3.8 Flash and Gemini 4 Carbon runs, and runs of every OSWorld model profile (Claude Sonnet 5.5, Opus 5.5 and Fable 5.2; GPT, GPT-6.2 Sol and GPT-6.3 Astra; KAN-168, KAN-361), each as its own
configuration, side by side; OSWorld 2.0 runs (KAN-497) are the Environment "OSWorld 2.0", with a run under other
step or task cost limits as its own configuration; parts of the full 360-task OSWorld list (KAN-524) are the Environment "OSWorld full", flagged as partial; Online-Mind2Web runs (KAN-263: 25 fixed tasks on live sites, graded by the benchmark's own WebJudge; a run the grader did not score, or left any task without a label, is imported flagged, for its spend only) are the Environment "Mind2Web", with the same model profiles; WebArena-Verified runs (KAN-496: 25 fixed tasks on one site, the shop admin, graded by its official checker in the run's own job; a run with any task the checker gave no verdict for is imported flagged, for its spend only) are the Environment "WebArena". One site (shop admin) only: compares only roughly with published scores over all 812 tasks; earlier runs of any other model still in the
database count only toward spend on the Cost tab. The Leaderboard's thin-against-full grid shows each cell's score with a 95% range and an Improved /
Regressed / No clear change badge against the previous run of that cell; clicking a cell
lists the tasks that flipped (`summary.score_range` and `summary.change`, written by the
importer; KAN-60, docs/evaluation.md).

- `index.html`, `app.js`, `style.css`: the page. Plain JS and inline SVG charts, no build step.
- `models.js`: the model display names (`PROFILE_NAMES`, `GEMINI_NAMES`), generated from `src/operon/agent/backends/model_adapter/models.yaml` by `python -m operon.models.catalog --write`; do not edit it by hand (KAN-377).
- `api/runs.js` (`GET /api/runs`): every run with its summary and config.
- `api/report.js` (`GET /api/report?key=<run key>`): one run with its per-task results.
- `api/tasks.js` (`GET /api/tasks`): every task result of every run, slimmed for the history and cost cards.
- `api/judge.js` (`GET /api/judge`): judge checks saved by `python -m evals.judge_check run labels.jsonl --save`, with what their judge calls cost.
- `api/freescore.js` (`GET /api/freescore`): the nightly free score (table `free_scores`, KAN-248), one row per night with its verdict line, merged PRs and the scenario and replay numbers; an empty list before the table exists. The Free score tab draws one small chart per number, with a marker between nights that merged PRs.
- `api/bill.js` (`GET /api/bill`): the monthly bill (KAN-514), read from Vercel Global Config, not the database. `server/bill.js` reads and checks it.
- `api/blob.js` (`GET /api/blob?url=<blob url>`): one screenshot or trace from the private Blob store.
- `server/db.js`: the Postgres pool the routes share, from `DASHBOARD_DATABASE_URL` (read-only role), else `DATABASE_URL`.
- `scripts/blob-upload.mjs`: uploads screenshots and traces to Vercel Blob for the importer.

Set `MONTHLY_BUDGET_USD` in the Vercel project's environment variables to see how
much of the monthly budget is used, the budget line on the month chart and what can
still be spent per day. Without it the tab shows spend and pace only.

The Cost tab counts what benchmark runs, grounding evals and judge checks spent. It
leaves out spend outside them: local runs, the Azure desktop VM, and GPU VM hours
while idle. The Monthly bill tab has what Operon is charged; each provider's billing page is the source.

## Monthly bill

The **Monthly bill** tab shows what Operon is charged: one month at a time (newest first) with its total against
the month's cap, the Model APIs, Cloud and Other totals, every cost with how sure the number is, and a month by
month table. It is not the Cost tab, which is what test runs spent by our own count. Monthly plans such as Claude
or Grok are not included.

The numbers live in Vercel Global Config (included on the Hobby plan, which has limits: one store, 250 writes and
50,000 reads a month). Create the store, connect it to the `operon-evals` project so the environment variable
`GLOBAL_CONFIG` holds its connection string (`https://global-config.vercel.com/<id>?token=<token>`), and redeploy.
The token is a secret. **This repository is public: real amounts, item names and notes never go in it**, only in
the store.

Each month is one key, `bill_YYYY-MM` (other keys are ignored). The numbers below are made up:

```json
{
  "month": "2026-12",
  "updated_at": "2026-12-25T03:00:00Z",
  "cap_usd": 100,
  "items": [
    {"group": "Model APIs", "item": "Example model", "usd": 12.34, "basis": "billed", "counted": true, "note": "From the example invoice"},
    {"group": "Cloud", "item": "Example cloud", "usd": null, "basis": "unknown", "counted": true}
  ]
}
```

A month is left out whole, and the page says why, when it breaks any of these rules:

- `month` matches the key; `updated_at` is an ISO date-time with `Z` or an offset; `cap_usd` is a number above 0.
- `items` has at least one cost, and no two share a `group` and `item`.
- `group` is `Model APIs`, `Cloud` or `Other`, and `item` is a name.
- `usd` is a number (negative for a refund) or `null` when not known, never missing.
- `basis` is `billed`, `estimated`, `from you`, `free plan` or `unknown`; `unknown` needs `usd` `null`.
- `counted` is `true` or `false` (`false` is shown but left out of the totals); `note` is text or absent.

A cost with `usd` `null` shows as "Unknown", is named under the total and is never counted as $0.

## Access

The dashboard is protected by Vercel's own login (Settings > Deployment Protection >
Vercel Authentication, scope "All Deployments", which covers the production URL and
is available on the Hobby plan). Only signed-in Vercel users with access to the
project, or someone holding a shareable link, can open the page or the API. With
protection turned off everything is public, screenshots included, so keep it on.
The local `npm run dev` server listens on 127.0.0.1 only.

The page also reads the bill storage, and the bill amounts are behind the same Vercel login, so keep protection on.
`MONTHLY_BUDGET_USD` (the Cost tab) and each month's `cap_usd` (the Monthly bill tab) are separate settings.

The page only reads the database, so give Vercel a read-only role rather than the
owner connection string the importer uses. In the Neon SQL editor:

```sql
CREATE ROLE dashboard_ro LOGIN PASSWORD '<a new password>';
GRANT CONNECT ON DATABASE neondb TO dashboard_ro;
GRANT USAGE ON SCHEMA public TO dashboard_ro;
GRANT SELECT ON bench_runs, bench_task_results TO dashboard_ro;
-- After the first `judge_check run --save` creates it:
GRANT SELECT ON judge_checks TO dashboard_ro;
```

The `free_scores` table (KAN-248) needs no step here: the importer grants `SELECT` on it to `dashboard_ro` itself when it makes the table, and skips the grant when the role does not exist. Until the table exists the Free score tab shows an empty state.

Then add a Vercel environment variable `DASHBOARD_DATABASE_URL` with that role's
connection string and publish again (see Deploy on Vercel). The API reads it before `DATABASE_URL`, which the
Neon integration manages (it holds the owner role and Vercel won't let you edit it).
The GitHub `DATABASE_URL` secret keeps the owner role, since the importer writes.

## Data

Results live in a Neon Postgres database connected to the Vercel project. Runs
are in two tables, created by the importer if missing:

- `bench_runs`: one row per benchmark run (mode, suite, backend, harness, model,
  start time, commit, workflow run, flag reason, `config` and `summary` as JSON).
- `bench_task_results`: one row per task in a run, and per attempt in a `--repeat`
  run (outcome, steps, seconds, cost and tokens as columns, the full result as JSON).
  Deleting a run deletes its tasks.

Grounding evals (`evals.grounding`) are stored as runs with mode and suite
`grounding` and no task rows: the Cost tab counts them, the Evals tab and the
Leaderboard leave them out.

The **Save run results to dashboard** workflow (`.github/workflows/dashboard-data.yml`) runs after
every "Run Operon on test tasks (paid)" run (manual batch or `/bench` comment), and every engine run started by hand ("Run click-accuracy test (engine)", "Run OSWorld test tasks (own VM)", "Run Online-Mind2Web web tasks (engine)", "Run WebArena-Verified web tasks (engine)",
"Run OSWorld 2.0 test tasks (own VM)", "Run Windows Agent Arena test tasks (own VM)", "Run OSWorld full list, one part (own VM)"; a Windows Agent Arena report is
not imported yet), cancelled ones included, and writes its reports to the database, using the
`DATABASE_URL` repository secret. Importing a report again replaces it. Run the workflow by hand to import older workflow runs
(`run_ids`; untick `screens` to leave their screenshots and traces out when the blob store is nearly full) or reports
committed at a git ref (`backfill_ref`).

From a terminal:

```bash
pip install -e ".[dashboard]"   # or: pip install "psycopg[binary]"
export DATABASE_URL=postgres://...
python -m evals.dashboard import .var/bench/full-20261024T012945Z.json
python -m evals.dashboard import path/to/artifacts --backend json --flag "why it is not comparable"
```

Flagged runs stay in the data but are hidden unless "Flagged runs" is on. A run is
flagged on its own when it stopped at its cost cap, ended early (`live_bench` saves
its report after every task, marked incomplete until the run finishes, so a crash,
timeout or cancelled workflow keeps what it spent), ran only some tasks
(`--only`/`--category`, saved as `partial-*.json`; `--skip-partial` leaves those out),
or made model calls with no price (a model missing from the price catalog, `models.yaml`, which would
count as $0).

## Screenshots and traces

`live_bench --keep-screens` (by hand) saves each task's graded screen and, for tasks
that did not pass, the whole run folder. An import with `--blob`, which the **Save run
results to dashboard** workflow uses (unless started by hand with `screens` unticked), uploads to Vercel Blob (`BLOB_READ_WRITE_TOKEN`
repository secret) the final screen of every task and, for those that did not pass, a zip of
the run folder and step screens (the first 40 of a failed task, the last 10 of any other).
Step screens and zips of runs older than 60 days can be cleaned up by `cleanup-blobs` (KAN-386). The links are stored in each task's result
(`screenshot_url`, `step_screenshots`, `trace_url`). In a run's detail, the Screen
column shows the final screen, and clicking a task that did not pass shows its
steps and the trace download. The Blob store is **private**: its files can't be read
without credentials, and the page loads them through `/api/blob`, which reads them as
the Vercel project (`BLOB_STORE_ID`, set when the store is connected to the project, or
`BLOB_READ_WRITE_TOKEN`). The benchmark workflows upload with the `BLOB_READ_WRITE_TOKEN`
GitHub secret. So the screenshots are
visible to whoever can open the dashboard (see [Access](#access)), and to no one else.

Without the secret, results are imported without screenshots.

## Alerts

Slack (`SLACK_WEBHOOK_URL` repository secret) gets critical alerts only, right away, from the "Save run results to dashboard" workflow:

- a run stopped at its cost cap (`MAX_RUN_COST_USD`, the workflows' `max_cost_usd` input),
- an OSWorld, OSWorld full, OSWorld 2.0, Mind2Web, WebArena or grounding run fell past the drop threshold against the last good run (KAN-258),
- a benchmark run failed (crashed or timed out; a run you cancel yourself sends nothing), or
- the dashboard import itself failed.

Without the secret, no alerts are sent.

## Run it locally

```bash
cd dashboard
npm install
DATABASE_URL=postgres://... npm run dev   # page and API on http://localhost:3000
npm test                                  # API route tests against a fake database, no network (KAN-261)
```

## Deploy on Vercel

The project is `operon-evals` (Root Directory `dashboard`, Framework Preset *Other*,
no build settings).

Pushes build nothing (`git.deploymentEnabled` is off in `vercel.json`, to stay under the free plan's
100 deployments a day, KAN-382), so there are no preview builds either. The workflow **Publish the eval
site (daily, midnight Chicago)** publishes `main` once a day; its **Run workflow** button publishes now.
It tries up to 3 times and needs the repository secret `VERCEL_DEPLOY_HOOK_URL`: create a hook for
branch `main` under **Settings > Git > Deploy Hooks** in the Vercel project and save its URL there.
A changed Vercel environment variable also reaches the site only with the next publish.

To connect the database: in the Vercel project, **Storage → Create Database →
Neon**, connect it to the project (this sets `DATABASE_URL`), then copy the same
connection string into the GitHub repository secret `DATABASE_URL`.
