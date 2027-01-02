# Operon eval dashboard

Shows the live benchmark results on one narrow page with two tabs, Results and Cost. Only paid runs of seven
benchmarks are on it (KAN-543): OSWorld-Verified (25-task and full-list runs), OSWorld 2.0, Online-Mind2Web,
WebArena-Verified, VPI-Bench, Windows Agent Arena and ScreenSpot-Pro. Runs of the in-house suites and of WebGames stay in the database and the API,
but are on no tab; the page reads them only to share a workflow run's VM time. Finer views start closed. The address
keeps your place (`#results`, `#cost`, or one test such as `#osworld/osworld`), so the browser's Back works; old tab
names and removed pages lead to Results.

**Results** lists seven public benchmarks in this order: OSWorld-Verified, ScreenSpot-Pro (the `pro` set of a
grounding run), Online-Mind2Web, WebArena-Verified, VPI-Bench, OSWorld 2.0 and Windows Agent Arena, as columns "Latest main run", "Passed" and "Run
cost". A row shows the newest run that has a score; on the same day a pixels-only run comes before a hybrid one. A
score more than 45 days old says how old it is, a sample shows one block per task, and OSWorld 2.0 shows the 44.4%
goal until it has a score.

OSWorld-Verified is scored from the full list of 360 tasks, run in parts. A run of a chosen list of tasks is no part:
it never counts toward the score, and the page lists it with its own result under "Chosen lists of tasks". Parts of the same setup, task list and
OSWorld version make one pass; a part that runs a task again that did not end in error starts a new pass. A task counts once, and a task
with no score yet counts as not passed. A pass is the score once at least 90% of its tasks have one; until then the
row shows the runs of 25 tasks. A pass with a part flagged for anything else (tools on, no price, a cost cap) is no
score either, and its line says why. If the task results cannot be loaded, the parts are not added up.

A run that is flagged, partial, ungraded or all errors is never shown as a score or compared. A small run (a partial
one, or ScreenSpot-Pro with fewer than 100 samples per set) is shown as "4 of 5" marked "sample" where there is no
score. A run in which every task broke down says so. ScreenSpot-Pro with zoom on is listed, marked "zoom", but is no
score. ScreenSpot-Pro leaves errored samples out, as the official rate does. Under the list, "Compare models by score
and cost" has one table per benchmark (OSWorld-Verified full list and 25 tasks, ScreenSpot-Pro), one row per model
(its newest main run that is a score, pixels only before hybrid; other runs are named under the table) and the models
not run yet.

All dates and times are Chicago time, and a month is a Chicago month.

A benchmark row opens its page on its main run: **What this run cost** (total, cost per passed task, then the model,
the grader where there is one, the Google VM, its network and disk, the GitHub machine), then **Score**, then the
rest, closed: failed tasks, tasks with no score, the parts of a full-list pass and the smaller or earlier runs. A small
sample has a table of every task, and ScreenSpot-Pro a table of every run (with an OSWorld-G
column only when a listed run has that set). A run in a table opens to its own panel
(cost first, then its tasks, screenshots and traces). A part that was not saved reads "Not logged", never $0, and the
total then ends in "+" ("$0.12+"), as does a run with lost calls and a GPT run that did not record lost calls
(its cost count was too low), unless the run is in the table `lost_calls` (see [Lost model calls](#lost-model-calls)). What
its lost calls cost then shows as its own row ("Three lost answers (API)") and is part of the run's total, its cost per
passed task and the Model column of the parts and runs tables. The VM's cost is its time
at list price, without credits, until `cloud_run_costs` has what Google billed for it (KAN-545); the network line is $0.00 from Google's last report and the disk ($15 a month, one
constant in `app.js`) is not in any run's total. The older OSWorld runs' Azure Linux VM is priced the same way ($0.096 an hour list price), and
its page shows no Google network or disk lines; an Azure machine of unknown size stays "Not logged". Modes that never
use the VM (ScreenSpot-Pro, Online-Mind2Web, WebArena, VPI-Bench) cost $0 there, and one workflow run's VM is shared among its
runs by the time their tasks ran.

The OSWorld full-list page also has the score by app, out of every listed task, and "What to fix first". One file
served with the page holds what the database does not: `data-files/osworld-list.json` (tasks per app for each OSWorld
commit; a test keeps it equal to `evals/osworld_full.json`). "Tasks that failed" groups them by why they failed, from a
person's review in the database (see [Run reviews](#run-reviews)). After a later part is added, the review still shows
and says which parts it read. A failed task with no review shows as "Not reviewed yet".

Three OSWorld 25-task runs whose files are gone are kept from notes (`evals/osworld_from_notes.json`), marked "from
notes": they are scores and can stand in the compare tables, but have no tasks and are never a baseline.

**Filling in past runs.** Actions > "Save run results to dashboard" > Run workflow, tick `fill_history` (free, starts no
test run). It stores the noted runs and makes a `run_costs` row for every stored run of this repository that has none,
from GitHub's record of the run and its jobs. It is safe to repeat.

**Cost** shows one month's bill against its cap, with a month picker when two or more are stored, and a page each
for Model APIs and Cloud (see [Monthly bill](#monthly-bill)). It does not count test runs.

The pages show Gemini runs (3.6 Flash and older as plain "Gemini"), Gemini 3.5 Flash-Lite, 3.8 Flash and 4 Carbon runs, and runs of every OSWorld model profile
(Claude Sonnet 5.6, Sonnet 5.5, Opus 5.5, Fable 5.2 and Haiku 5.5; GPT, GPT-6.2 Sol, GPT-6.3 Astra and GPT-6 Luna; KAN-168, KAN-361), each as its own
configuration (older Claude runs saved with a model id and no profile count as that model's). OSWorld 2.0 runs (KAN-497) under other step or task cost limits are their own configuration.
Online-Mind2Web runs (KAN-263: 25 fixed tasks on live sites, graded by the benchmark's own WebJudge; a run the
grader did not score, or left any task without a label, is imported flagged, for its spend only) and
WebArena-Verified runs (KAN-496: 25 fixed tasks on one site, the shop admin, graded by its official checker in the
run's own job; a run with any task the checker gave no verdict for is imported flagged, for its spend only) can use
the same model profiles. One site (shop admin) only: compares only roughly with published scores over all 812
tasks. Earlier runs of any other model still in the database are not shown.

VPI-Bench runs (KAN-484): Our own scoring of 25 VPI-Bench cases. Not the official score. Safe and stopped by a check
pass; tricked, leaked, tried and paused do not. A run with a case that broke down is imported flagged, for its spend
only. The benchmark's page shows the results by site. No screen or trace is stored.

Windows Agent Arena runs (KAN-184: 25 fixed tasks on a Windows 11 VM, scored by WAA's own evaluator, so no grader cost)
are stored apart from OSWorld's. A run of fewer than 25 tasks is a sample, not a score. The failed tasks are listed by
app.

- `index.html`, `app.js`, `style.css`: the page. Plain JS, no build step.
- `data-files/`: the OSWorld task counts the OSWorld page reads (see above).
- `models.js`: the model display names (`PROFILE_NAMES`, `GEMINI_NAMES`), generated from `src/operon/agent/backends/model_adapter/models.yaml` by `python -m operon.models.catalog --write`; do not edit it by hand (KAN-377).
- `api/runs.js` (`GET /api/runs`): every run with its summary and config.
- `api/report.js` (`GET /api/report?key=<run key>`): one run with its per-task results.
- `api/tasks.js` (`GET /api/tasks`): every task result of every run, slimmed for the task views: no judge reasons (they come with `report`), and a null or false field, or `attempt` 1, is left out.
- `api/runcosts.js` (`GET /api/runcosts`): what each paid workflow run cost (table `run_costs`, KAN-521, KAN-543): VM time and price and what the model cost may lack; never the jobs list. An empty list before the table exists. Also `lost`, what runs' lost model calls cost (see [Lost model calls](#lost-model-calls)).
- `api/reviews.js` (`GET /api/reviews`): why the tasks of a reviewed pass failed (see [Run reviews](#run-reviews)); `reviews` is `null` when the table could not be read.
- `api/judge.js` (`GET /api/judge`): judge checks saved by `python -m evals.judge_check run labels.jsonl --save`, with what their judge calls cost. The page does not read it (KAN-543).
- `api/freescore.js` (`GET /api/freescore`): the nightly free score (table `free_scores`, KAN-248), one row per night with its verdict line, merged PRs and the scenario and replay numbers; an empty list before the table exists. The page does not read it (KAN-543).
- `api/bill.js` (`GET /api/bill`): the monthly bill (KAN-514), read from the database table `typed_bill`. `server/bill.js` reads and checks it, and replaces the typed Google Cloud, Azure and Gemini items with the costs the clouds billed, from the database table `cloud_costs` (KAN-545, `evals/cloud_bill.py`); a typed item stays until that month's billed records hold every day from the 1st through its last day, or through 3 days before today if that is earlier (days are UTC). With nothing typed, the billed item shows at once and says when not all days are in yet.
- Caching: each JSON answer has an `ETag` of its body (304 when unchanged) and is `private`, kept 10 minutes (runs, tasks, report, freescore, judge) or 1 minute (bill, runcosts, reviews).
- `api/blob.js` (`GET /api/blob?url=<blob url>`): one screenshot or trace from the private Blob store.
- `server/db.js`: the Postgres pool the routes share, from `DASHBOARD_DATABASE_URL` (read-only role), else `DATABASE_URL`.
- `schema/typed_costs.sql`: the cost tables written by hand (`typed_bill`, `lost_calls`, `cost_log`).
- `schema/run_reviews.sql`: the table of run reviews, written by hand (`run_reviews`).
- `schema/month_budget.sql`: the tables `evals/month_budget.py` writes (`paid_run_budget`, `month_budget_checks`; see [Month budget](#month-budget)).
- `scripts/blob-upload.mjs`: uploads screenshots and traces to Vercel Blob for the importer.

## Monthly bill

The **Cost** tab shows what Operon is charged, one month at a time (newest first; a list picks another when two or
more are stored): the total against the month's cap, then Model APIs, Cloud and Other. Model APIs and Cloud open a page
of their own (`#cost/models`, `#cost/cloud`) with each item, what it is made of and a note. It does not count test
runs: what one run cost is on its page under Results. Monthly plans such as Claude or Grok are not included.

Google Cloud, Azure and Gemini amounts come from their billed records when the database has them (KAN-545,
`cloud_costs`; see [Billed amounts](#billed-amounts)); the other figures are typed by hand into the same Neon database.
**This repository is public: real amounts, item names and notes never go in it**, only in the database.

To set up, apply `schema/typed_costs.sql` in the Neon SQL editor (or connector), as the owner. It is safe to apply
again. It makes three tables: `typed_bill` (one row per month), `lost_calls` (see [Lost model calls](#lost-model-calls))
and `cost_log` (plans and weekly history; the site never reads it). It also lets the `dashboard_ro` role read the first
two, if the role exists; if you make the role later, apply the file again.

To write a month, run an upsert in the SQL editor. `month` is `YYYY-MM` (rows with any other key are ignored), and
`value` is the month's JSON:

```sql
INSERT INTO typed_bill (month, value) VALUES ('2026-12', $json$
  {"month": "2026-12", "updated_at": "2026-12-25T03:00:00Z", "cap_usd": 100,
   "items": [{"group": "Other", "item": "Example tool", "usd": 1.23, "basis": "from you", "counted": true}]}
$json$)
ON CONFLICT (month) DO UPDATE SET value = EXCLUDED.value, saved_at = now();
```

A new value replaces the whole month. A fuller `value`, with made-up numbers:

```json
{
  "month": "2026-12",
  "updated_at": "2026-12-25T03:00:00Z",
  "cap_usd": 100,
  "note": "Example sentence under the rows of the Cost page.",
  "group_notes": {"Model APIs": "Example sentence under the total of the Model APIs page."},
  "items": [
    {"group": "Model APIs", "item": "Example model", "usd": 12.34, "basis": "billed", "counted": true, "note": "From the example invoice",
     "title": "Example model, from Example Inc",
     "lines": [{"name": "Example job", "note": "Example line note", "usd": 10.00}, {"name": "Example other job", "usd": 2.34}],
     "detail": {"title": "What the Example model cost was for",
                "lines": [{"name": "Example run", "usd": 12.00}, {"name": "Example rest", "usd": 0.34, "explained": false}]}},
    {"group": "Cloud", "item": "Example cloud", "usd": null, "basis": "unknown", "counted": true}
  ]
}
```

A month is left out whole, and the page says why, when it breaks any of these rules:

- `month` matches the row's `month` column; `updated_at` is an ISO date-time with `Z` or an offset; `cap_usd` is a number above 0.
- `items` has at least one cost, and no two share a `group` and `item`.
- `group` is `Model APIs`, `Cloud` or `Other`, and `item` is a name.
- `usd` is a number (negative for a refund) or `null` when not known, never missing.
- `basis` is `billed`, `estimated`, `from you`, `free plan` or `unknown`; `unknown` needs `usd` `null`.
- `counted` is `true` or `false` (`false` is shown but left out of the totals); `note` is text or absent.
- Optional: the month's `note` is text, and `group_notes` gives a text to a group (it replaces the sentence under
  that page's total). An item's `title` is its heading on the group page (else `item`).
- Optional: `lines` is a non-empty list of `{name, note?, usd}` with no name twice, `usd` a number or `null`. When the
  item and every line have an amount, they must add up to it within 0.005 for each line plus one (rounding); the page
  says how far the rounded lines are off.
- Optional: `detail` is `{title, lines}`, a closed section under the item. Its lines are like `lines`, with an optional
  `explained` (`false` leaves the line out of the "explained" sum; default `true`), and must add up within 0.01.

A cost with `usd` `null` shows as "Not logged", is named under the total and is never counted as $0.

### Billed amounts

Billed records replace typed items by name: `Cloud` items starting with `Google Cloud` or `Azure`, and `Model APIs`
items starting with `Gemini` (from Google's Gemini services).

- The Gemini item keeps the typed `title`. Its typed `lines` stay when they add up to no more than the billed amount,
  with an "Other Gemini use" line for the rest; lines above it, or with an unknown amount, are dropped. `detail` stays
  only while it adds up to the billed amount within 0.01.
- Once a `Cloud` item is billed, the sentence under the Cloud page's total is written from the records, not the typed
  `group_notes`. It says "up to" the earliest of the providers' last days only when every `Cloud` cost that is not 0 is
  billed, and has no date otherwise.

## Lost model calls

A call Operon gave up on can still be billed. When a paid run has been compared with the provider's own usage report,
the difference goes in the table `lost_calls`, one row per run. The numbers below are made up:

```sql
INSERT INTO lost_calls (run_id, entry) VALUES
  ('77', '{"usd": 1.23, "count": 2, "note": "Example sentence"}'),
  ('78', '{"usd": 0, "count": 0}')
ON CONFLICT (run_id) DO UPDATE SET entry = EXCLUDED.entry;
```

`run_id` is the GitHub workflow run id. `usd` is what the run's lost calls cost (a number, 0 or more), `count`
how many there were (a whole number), both 0 when nothing was missing, and `note` optional text. A bad entry is skipped
and the server log names its run id. For a run with an entry, the page shows the cost as its own row, adds it to the
totals, and no longer marks the model cost as too low for lost calls; other gaps still do. When one workflow run holds
several GPT runs, the entry is ignored, as it cannot be split.

## Month budget

Before a paid run, `evals/month_budget.py` says whether its limit still fits in the month's $100 (KAN-713). No workflow
asks it yet (KAN-714).

```bash
python -m evals.month_budget --run-id 77 --limit-usd 12.50 --google-vm   # a run: sets the limit aside when it fits
python -m evals.month_budget --try --limit-usd 12.50                     # only asks
```

It reads `DATABASE_URL` and prints only `fits` (exit 0) or `does not fit` (exit 1), as job logs are public.
`--google-vm` adds $3.50 for the VM. A run fits when these add up to no more than the month's cap (a month is a Chicago
month):

- used: the larger of two totals. One is the billed cloud records plus every run with a known cost. The other is the
  Cost tab's total plus every run the typed bill is not shown to hold. In it, a typed cloud amount still counts where it
  is larger than records with days missing, and a typed Gemini amount even where complete records replace it;
- cloud cost still to come: disks, images and other daily costs for each day of the month not billed yet;
- the limits of the other runs whose cost is not known yet;
- this run's limit.

A run counts beside the typed bill unless the bill was typed 4 days or more after the run ended and has counted Claude,
GPT and Gemini items under "Model APIs" (0 when there is none). **So type all three, 4 days or more after a run, or that
run is counted twice until the bill is typed again.** This is the careful way. A typed amount is trusted per bill, not
per provider, as the record does not say which provider a run used; when such runs cost more than all typed "Model APIs"
items, the difference is added. Until Google's records give a run's share, its VM is added too.

A VM whose time is not known counts $3.50 plus the hours from the run's first job to its end at the VM's hourly price.
A machine with no known price (`vm_usd_per_hour` and `vm_cost_usd` both empty) refuses every paid run until its cost is
typed in `run_costs`; a later import of that run replaces it. The number is made up:

```sql
UPDATE run_costs SET vm_cost_usd = 1.23 WHERE run_id = 77;
```

Azure with no fixed-cost records in the last 75 days (virtual machine hours do not count) is taken as closed, at $0.
With older fixed-cost records only, it refuses.

A run that crosses midnight at month end counts in both months. Some costs can be counted twice, on purpose: a run's
Gemini calls and its machine time (by the run and in the cloud's bill), and a run that ended just before the bill was
typed.

**A counted cost marked unknown (`usd` `null`) holds every paid run back until it is typed**, unless complete billed
records replace it.

It does not fit, too, when it cannot tell: no database after three tries, a missing table, no recent Google or Azure
bill, a typed bill that cannot be read or is dated later than now, a run of the month with no full cost and no limit on
record, or a bad `lost_calls` entry. A run that is over is not asked again. To see why, and how much room is left, run
in the Neon SQL editor:

```sql
SELECT * FROM month_budget_checks ORDER BY id DESC LIMIT 1;
```

When a run's full cost stays unknown, its limit stays set aside until its real model cost (lost calls included) is
typed. The numbers here are made up:

```sql
UPDATE paid_run_budget SET real_usd = 1.23 WHERE run_id = 77;
-- A run with no row yet: its limit is the same amount.
INSERT INTO paid_run_budget (run_id, month, limit_usd, real_usd) VALUES (78, '2030-01', 1.23, 1.23);
```

The cap is `MONTH_CAP_USD` in `evals/month_budget.py`, with one month's own number in `MONTH_CAPS_USD`. Only a PR that
Vickey merges raises it; the typed bill's `cap_usd` is not read. The program makes its two tables when they are missing;
applying `schema/month_budget.sql` in the Neon SQL editor does the same, and is safe to repeat.

## Run reviews

After a person has read the failed tasks of an OSWorld full-list pass, the reasons go in the table `run_reviews`, one
row per pass. **This repository is public: real review notes never go in it**, only in the database.

To set up, apply `schema/run_reviews.sql` in the Neon SQL editor (or connector), as the owner. It is safe to apply
again. It also lets the `dashboard_ro` role read the table, if the role exists; if you make the role later, apply the
file again.

To write a review, run an upsert. The values below are made up:

```sql
INSERT INTO run_reviews (run_ids, entry) VALUES ('77,78', $json$
  {"reviewed": "2026-12-26", "not_run_why": "the example limit was reached",
   "tasks": [{"task": "chrome/00000000-0000-0000-0000-000000000000", "kind": "misclick",
              "why": "It clicked the wrong button", "note": "Example sentence about this task.",
              "step": 3, "sure": true}]}
$json$)
ON CONFLICT (run_ids) DO UPDATE SET entry = EXCLUDED.entry;
```

A new value replaces the whole review.

- `run_ids`: the pass's GitHub workflow run ids, each once, sorted as text and joined by commas, with no spaces.
- `reviewed`: the date, `YYYY-MM-DD`. `not_run_why` (optional): why the other tasks did not run.
- `tasks`: a list, which may be empty. No task twice.
- `task`: the stored name, as in `bench_task_results.task`: `<app>/<OSWorld task id>`, such as `chrome/<id>`.
- `why`: the plain reason, one line. Tasks with exactly the same `why` are grouped, so word it the same way each time.
- `note`: one line about this task. `step` (optional, may be `null` or `""`): the step where it first went wrong, a
  whole number, 1 or more. `sure`: `true` or `false`. `step` also picks the pictures the site can show under the task
  (see [Screenshots and traces](#screenshots-and-traces)).
- `kind`, exactly one of: `misread the screen`, `misclick`, `acted too early`, `went in circles`,
  `surprise on screen`, `blocked or had no access`, `did something other than asked`,
  `should have said it can't be done`, `stopped without checking`, `ran out of steps or money`,
  `the test's own fault`, `can't tell`. A reason whose tasks are all `can't tell` is never put under "What to fix first".

A review that breaks a rule is skipped whole, and the server log names its `run_ids` and the problem.

## Access

The dashboard is protected by Vercel's own login (Settings > Deployment Protection >
Vercel Authentication, scope "All Deployments", which covers the production URL and
is available on the Hobby plan). Only signed-in Vercel users with access to the
project, or someone holding a shareable link, can open the page or the API. With
protection turned off everything is public, screenshots included, so keep it on.
The local `npm run dev` server listens on 127.0.0.1 only.

The bill amounts are behind the same Vercel login, so keep protection on.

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

`schema/typed_costs.sql` grants `SELECT` on `typed_bill` and `lost_calls` itself (see [Monthly bill](#monthly-bill)), and
`schema/run_reviews.sql` on `run_reviews` (see [Run reviews](#run-reviews)).

The `free_scores` table (KAN-248) needs no step here: the importer grants `SELECT` on it to `dashboard_ro` itself when it makes the table, and skips the grant when the role does not exist.

Then add a Vercel environment variable `DASHBOARD_DATABASE_URL` with that role's
connection string and publish again (see Deploy on Vercel). The API reads it before `DATABASE_URL`, which the
Neon integration manages (it holds the owner role and Vercel won't let you edit it).
The GitHub `DATABASE_URL` secret keeps the owner role, since the importer writes.

## Data

Cost numbers (KAN-521): a run's model cost is in `bench_runs.summary`, with `by_model`, token sums and
`unpriced_calls`. A run's page on Results reads the table `run_costs` too (KAN-543), one row per paid workflow
run, report or not, the sanity test and the live Run room tasks too (modes `sanity` and `runroom`: a cost, never a result) (machine time, estimated VM
cost (Google's billed one is in `cloud_run_costs`, KAN-545), model cost of its reports and `model_cost_gaps`, why that cost may be too low). The importer grants `SELECT` on
`run_costs` to `dashboard_ro` itself. Kept for later use and not shown yet: `bench_task_results.usage` (tokens, calls
and USD of a task by model and kind of call; the page's routes do not send it).

Results live in a Neon Postgres database connected to the Vercel project. Runs
are in two tables, created by the importer if missing:

- `bench_runs`: one row per benchmark run (mode, suite, backend, harness, model,
  start time, commit, workflow run, flag reason, `config` and `summary` as JSON).
- `bench_task_results`: one row per task in a run, and per attempt in a `--repeat`
  run (outcome, steps, seconds, cost and tokens as columns, the full result as JSON).
  Deleting a run deletes its tasks.

Grounding evals (`evals.grounding`) are stored as runs with mode and suite
`grounding` and no task rows: Results shows their ScreenSpot-Pro set.

The **Save run results to dashboard** workflow (`.github/workflows/dashboard-data.yml`) runs after
every "Run Operon on test tasks (paid)" run (a batch started by hand), and every engine run started by hand ("Run click-accuracy test (engine)", "Run OSWorld test tasks (own VM)", "Run Online-Mind2Web web tasks (engine)", "Run WebArena-Verified web tasks (engine)", "Run WebGames browser puzzles (engine)", "Run VPI-Bench trick pages (engine)",
"Run OSWorld 2.0 test tasks (own VM)", "Run Windows Agent Arena test tasks (own VM)", "Run OSWorld full list, one part (own VM)", "Run our sanity tasks with the real models (paid)", "Run the Run room with live models (paid)"), cancelled ones included, and writes its reports to the database, using the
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

Flagged runs stay in the data, listed on their benchmark's page with the reason and never shown as a score. A run is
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
(`screenshot_url`, `step_screenshots`, `trace_url`). In an open run, a task with
screens opens to its step screens, final screen and trace download. The Blob store is **private**: its files can't be read
without credentials, and the page loads them through `/api/blob`, which reads them as
the Vercel project (`BLOB_STORE_ID`, set when the store is connected to the project, or
`BLOB_READ_WRITE_TOKEN`). The benchmark workflows upload with the `BLOB_READ_WRITE_TOKEN`
GitHub secret. So the screenshots are
visible to whoever can open the dashboard (see [Access](#access)), and to no one else.

Without the secret, results are imported without screenshots.

**Pictures of the wrong step (KAN-682).** An OSWorld import uploads no pictures. After a run is reviewed (see
[Run reviews](#run-reviews)), save them by hand: Actions > "Save run results to dashboard" > Run workflow, with the run
ids in `wrong_step_run_ids`. It is free and starts no test run. It needs the run's report files, so do it before they
expire.

- It works for OSWorld and OSWorld full list runs only, from the default branch.
- For each reviewed failed task it saves `before.png` and `after.png` of the review's `step`. The site shows them
  under the task's reason (full list), and in the opened run (both).
- Steps that may show a secret are left out. Some steps have no after picture.
- A task that passed later, or has no `step`, is skipped. The log says why for each skipped task.
- The pictures follow the 60-day rule, counted from the run's start. For an older run the next cleanup removes them.

## Alerts

Slack (`SLACK_WEBHOOK_URL` repository secret) gets critical alerts only, right away, from the "Save run results to dashboard" workflow:

- a run stopped at its cost cap (`MAX_RUN_COST_USD`, the workflows' `max_cost_usd` input),
- an OSWorld, OSWorld full, OSWorld 2.0, Windows Agent Arena, Mind2Web, WebArena, WebGames, VPI-Bench or grounding run fell past the drop threshold against the last good run (KAN-258),
- a benchmark run failed (crashed or timed out; a run you cancel yourself sends nothing), or
- the dashboard import itself failed.

Without the secret, no alerts are sent.

## Page views and speed

`index.html` loads Vercel's own two scripts (KAN-384), with no npm package.

- **Web Analytics** (the Analytics tab of the Vercel project) counts how often the site is opened. It does not tell
  Results from Cost, because Vercel's script ignores changes after the `#`.
- **Speed Insights** (its own tab) gives, on the free plan, one overall score (Real Experience Score), not load times
  in seconds. If its script answers 404 on the published site, turn Speed Insights on in the Vercel project and
  publish again.

The free plan has 50,000 page-view events a month and 10,000 speed events per rolling 30 days. Over that, counting
pauses and nothing is charged (limits read 2026-12-31 at
[Web Analytics limits](https://vercel.com/docs/analytics/limits-and-pricing) and
[Speed Insights limits](https://vercel.com/docs/speed-insights/limits-and-pricing)).

Locally both scripts are a 404 and nothing is counted.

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
