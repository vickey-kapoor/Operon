# OSWorld benchmark runner (KAN-169)

`Actions > Run OSWorld test tasks (own VM) > Run workflow` runs Operon on a fixed 25-task subset of
OSWorld-Verified (`evals/osworld_subset.json`) and scores it with OSWorld's own checkers. OSWorld 2.0 and Windows Agent
Arena run on the same VM from their own workflows, `osworld-v2-bench.yml` and `waa-bench.yml`, and so does one part of
OSWorld's full list, `osworld-full-bench.yml` (sections below). The sanity test (`sanity.yml`, KAN-605) runs on it too:
15 tasks of our own (documents, web, spreadsheets, files and judgment; one easy, medium and hard each; browser and
desktop) with three models, started by hand after Vickey's OK. The five easy tasks are the stop sign before a paid
benchmark; a failed medium or hard one is information about the model. Never a public score. With all three models it is
estimated, never measured, at $1 to $2 of model credits (cap $2 at most) plus about $0.50 to $1 of machine time, and it
needs one Approve click.
It is manual only: it spends Gemini credits (on gemini-3.6-flash about $0.06 a task until 2026-12-31 and twice that from 2027, estimated as half of the last full 25-task run's saved $3.11, which used the old 3.5 Flash price; the Claude Fable 5.2 and GPT-6.3 Astra tiers cost about 4x
Claude Sonnet 5.5 per token, prices in `models.yaml`, the one model catalog, KAN-377; after editing it run `python -m operon.models.catalog --write`), so you
pick how many tasks and the cost cap each time. Those two tiers cost about 10.7x gemini-3.6-flash (16x to 27x the default, gemini-3.5-flash-lite, $0.30/$2.50) per token until 2026-12-31 ($8/$40 against $0.75/$3.75 per million in/out) and 5.3x from 2027 ($1.50/$7.50); claude-opus-5-5 and gemini-4-carbon, $4/$20, both cost about 5.3x until 2026-12-31 and 2.7x from 2027, so set the cap from the price (estimated from per-token prices, not measured). OpenAI bills cache writes at 1.25x the input price (gpt-6.3-astra $10, gpt-6.2-sol and gpt-6.1-sol $2.50 per million, per OpenAI's model pages), and the cost cap counts them at that price. The done check (when `donecheck` is on) still uses `OPERON_DONE_CHECK_MODEL` (`Settings.done_check_model` in `src/operon/core/settings.py`), gemini-3.5-flash-lite by default, whatever `gemini_model` the run uses.

It runs on the Google Cloud VM `operon-osworld` (KAN-224; project `propane-cubist-479515-c5`, zone
`us-central1-a`), made with Terraform in `infra/gcp` (see `infra/gcp/README.md`; a change there is
`needs-vickey`, KAN-279). It used to run on the Azure VM `operon-linux`, which was deleted.

```
check      free, no secret and no VM: checks the settings, sizes the bench job's timeout and picks the runner's label
start-vm   (osworld-vm-start.yml) check keys, prove the token and remove leftover runners (jit-runner.sh cleanup), start
           the VM (gcloud compute instances start operon-osworld, Google Cloud OIDC sign-in), mint the one-job runner
bench      approved by the same click as start-vm, then waits for that runner on operon-osworld:
           scripts/osworld-vm/setup.sh, then python -m evals.osworld
stop-vm    (osworld-vm-stop.yml) gcloud compute instances stop operon-osworld (always, even when the run fails); the
           next run's start-vm tries to remove a leftover runner
```

`osworld-v2-bench.yml` and `waa-bench.yml` have the same `check`, `start-vm` and `stop-vm`, with their own task or image
jobs in place of `bench`, and `osworld-full-bench.yml` has its own `bench` and one job before `check`, `earlier`, which
gets the reports of earlier runs and runs no code of this repository. All four share `osworld-vm-start.yml` and `osworld-vm-stop.yml`,
and so does `sanity.yml` (jobs `check-inputs`, `start-vm`, `run`, `stop-vm`).

The `bench` job runs on a one-job (just-in-time) runner (KAN-195). `start-vm` mints it through the GitHub API
under a label the `check` job made unique to the run (`operon-osworld-<run id>-<attempt>-<random>`) and puts the VM script that starts
it on the VM's metadata key `operon-jit-script` (`gcloud compute instances add-metadata --metadata-from-file`, so
the config is never in a command line). The VM's `operon-jit-watch` service runs that script once; the runner
takes that one job and is gone. As soon as the runner is online, or when it never comes online, `start-vm` takes
the key off the metadata again (a failed removal fails the job), and `stop-vm` clears it once more. The label
carries a random suffix, so cells of one batch do not clash and it cannot be guessed from the public run id. No
lasting runner stays registered, so another workflow, such as an approved fork PR's, has no standing runner to
target on the VM. A runner whose job never started stays registered, offline and unusable, until the next run's
`start-vm` tries to remove it (a failed delete only warns; a failed listing of the runners fails `start-vm`
before the VM starts, and so does a token that cannot register runners). The logic is `scripts/bench-runners/jit-runner.sh` (`cleanup`, then `start` with
`VM_CLOUD=gcp`; `remove` is kept for removing a runner by hand, no workflow calls it)
and `scripts/bench-runners/vm-linux.sh` (runs on the VM; it hands the config to the runner in the
`ACTIONS_RUNNER_INPUT_JITCONFIG` variable, never on its command line).

Inputs: `limit` (first N tasks; 5 = the pilot, 25 or 0 = all), `only` (one task id prefix),
`max_cost_usd` (stop starting tasks past this; use 8 for all 25), `max_steps` (1 to 200), `model` (a model profile besides Gemini,
see `docs/configuration.md`; empty = Gemini) and `gemini_model` (`gemini-3.5-flash-lite` default, `gemini-3.6-flash`, `gemini-3.8-flash` or
`gemini-4-carbon`; only when `model` is empty). The report
(`osworld-*.json`, per-task pass/fail, cost, seconds), the log and each task's Operon run folder
(screenshots of the task VM, model I/O, traces) are uploaded as the `osworld-report` artifact, so a failed task can be diagnosed from it.
Each task's Operon output (the exit code or a timeout note, then stdout and stderr) is saved in `osworld-logs/<task id>.log` and uploaded too, so a task that fails at startup still shows its error. The log's tail is on the run's summary page.

A task that raises (VM reset, `wait_for_desktop`, Operon, `evaluate`, or a missing task file) does not stop the run: it is
recorded with score 0 and `status: "error"`, a `::warning::` is printed, and the next task starts. Ctrl+C
still stops the run, and the report is saved. The interrupted task keeps a row with what it spent, marked `cut_off`;
it is left out of the task count, the errors and the rates. Each result has `status` (`passed`, `failed`, `timed_out` or `error`),
`error` (the exception, or null), `run_status` and `stop_reason` (read from the Operon run's `state.json`, null if
it has none), plus `run_id`, `cost_usd`, `usage` (calls, tokens and USD, by model and kind of call), `seconds`, `note` and `log`.
The report also has `prices` (the list prices of the models called). An error after Operon ran keeps its cost and
run id, so it still counts toward the cost cap. The summary adds `errors` and `timed_out` counts.

Cost cap (KAN-507): the runner reads a task's spend every 5 s while `operon run` works, and stops it when the spend
reaches what is left of `--max-cost-usd`, or `--max-task-cost-usd` if that is smaller (default 0 = no separate task
cap). The end state is still scored. The row has `cost_capped: true`, `failure_cause: "cost_limit"` (unless it passed)
and counts one lost call for the call in flight. It is not an error. Each task's `operon run` has its own process group,
which is killed whole when the task ends, times out, is capped or the runner is interrupted or signalled.

Timeout: the `bench` job's `timeout-minutes` is sized to the tasks chosen, `30 + 35 * tasks` (30 min for
`setup.sh`; 25 min task timeout plus 10 min for VM reset and boot, desktop wait, settle, evaluate and video
render per task): 905 for 25 tasks, 205 for 5, 65 for 1. The `check` job computes it with
`python -m evals.osworld --job-minutes [--limit N | --only ID]`, which is free and needs no VM.

Scoring: OSWorld's `DesktopEnv.evaluate()` decides pass or fail, never Operon's own done-check.
Runs use the thin harness with `OPERON_AUTO_CONFIRM=on` (Operon answers the model's own
"require confirmation" pause, because nobody can click Resume), `OPERON_TOOLS=off`, `OPERON_STRUCTURE=off` and the
OSWorld app catalog. Report scores as run with those.

Hybrid switch (KAN-276): `--hybrid on` (workflow input `hybrid`, batch word `hybrid`) is off by default. It sets
`OPERON_TOOLS=all` and `OPERON_STRUCTURE=on`, so the model can also read screen structure and use file and shell tools
on the task VM, plus `http_get`, which is fetched from the runner machine behind the address guard. Runs are in auto
mode, so `run_shell` and `http_get` run without asking. The file guard would wait for a person on any path the task
does not name, which nobody can answer in a run, so a hybrid run sets `OPERON_ALLOWED_FILE_ROOTS` to `/home`, `/tmp`
and `~`; any other path still stops the task. It is Gemini only for now: with `--model` (batch `model=`, workflow
input `model`) it is refused before anything runs, because the model adapter does not pass the tools or structure on.
It needs KAN-273 merged: without the OSWorld tool runner every task would fail Operon's environment check (it refuses
`OPERON_TOOLS` other than `off` for osworld), so the runner checks for it first and stops before any task VM boots. In
the workflow, both refusals come before the Google Cloud VM starts; the import check on the VM runs again after.
A hybrid run is its own cell and label (`· hybrid`).

Password line (KAN-540): OSWorld, OSWorld 2.0 and OSWorld full-list runs (not the free 2.0 demo, which asks no model)
end each task text with OSWorld's own line, "My computer's password is '...', feel free to use it when you need sudo
rights.", as OSWorld's agents are told. The password is the test VM's public one, printed in OSWorld's docs, so it is no
secret. The report says `password_line` and the dashboard gives the run its own cell: its scores are not compared with
earlier ones, and a full-list run started before the line cannot be resumed.

Running plan and planner model (KAN-516): two more switches, both off by default. Both work with Gemini or `--model`,
and with hybrid and the done check.

- `--running-plan on` (workflow input `running_plan`, batch word `running_plan`) sets `OPERON_RUNNING_PLAN=on`: the
  screen model keeps its own plan. Cell and label: `· running plan`.
- `--planner <Claude model>` (workflow input `planner`, batch word `planner=<id>`) sets `OPERON_SUBTASK_PLANNER=on`
  and `OPERON_SUBTASK_PLANNER_MODEL`: a planner model gives the screen model one subtask at a time. The ids are
  `claude-sonnet-5-6`, `claude-sonnet-5-5`, `claude-opus-5-5`, `claude-fable-5-2` and `claude-haiku-5-5`. Cell and label: `· planner Claude Opus 5.5`.

The two together are refused, because with a planner the screen model keeps no plan of its own. A planner needs
`ANTHROPIC_API_KEY`, even with a Gemini screen model: without it the run stops before the VM starts. It spends Anthropic
credits on top of the screen model, so it needs Vickey's OK for that cost. No cost has been measured. Its calls count
toward the cost cap, also while the task runs. A run with either switch saves no replay recordings. A planner call
can take up to 90 s and counts in the task's 25 minute limit, so compare `timed_out` per arm.

Done proof (KAN-541): off by default. `--done-proof on` (workflow input `done_proof`, batch word `doneproof`) sets
`OPERON_DONE_PROOF=on`: the model is asked which step shows each part of the task, and a check of the run log may send
its done back, at most twice a run. The check makes no model call of its own, but each done sent back means extra
steps, which cost money. It works with Gemini or `--model`, and with hybrid, the done check, the running plan and a
planner. Cell and label: `· done proof`. A run with it saves no replay recordings.

Exact task (KAN-671): off by default. `--exact-task on` (workflow input `exact_task`, no batch word) sets
`OPERON_EXACT_TASK=on`: one line in the model's instructions says to do what the task asks and nothing more. It works
with Gemini or `--model`, also on the full list (`evals.osworld_full`), where runs with and without it are never
joined; an older report counts as off. Label: `· exact task`. A run with it saves no replay recordings.

Comparing hybrid with vision-only: run the two as a pair in one batch (`osworld cap=8` and `osworld hybrid cap=8`), so
both run the same commit; a repeated cell is refused, so each pair is its own batch and that day's one paid run. The
pair's caps add up to $16, above the $10 default batch cap, so start it by hand with the
`max_total_usd` input set to 16, with Vickey's OK for that amount. The last full 25-task run's saved
$3.11 used the old 3.5 Flash price (about half that until 2026-12-31, estimated), and the default `cap=3` leaves
little or no room from 2027, so set the same higher cap on both arms, and leave out a run whose report shows `budget_stop`. Both arms have
the same step limit and job timeout, but structure reads and shell commands take longer, so compare `timed_out` per
arm too. A hybrid file call outside the allowed folders stops its task, which counts against that arm only, so count
those stops per arm from each result's `stop_reason`. The dashboard keeps the latest run of each cell, so average the
pairs from their reports, and note each run's commit from its Actions run.

## One-time setup

1. Create the VM and the sign-in with Terraform and set the repo variables `GCP_WORKLOAD_IDENTITY_PROVIDER`
   and `GCP_SERVICE_ACCOUNT` from its outputs: `infra/gcp/README.md` has the steps. Nothing has to be done on
   the VM by hand: its startup script installs Docker, Python, git and the Actions runner binaries (unpacked
   only, never configured) on its first start.

2. The `paid-runs` environment secret `RUNNER_ADMIN_TOKEN` (Settings > Environments > paid-runs, not a repo
   secret): a fine-grained personal access token for this repository only, permission Administration: read
   and write, nothing else. Make a NEW token for the environment and revoke the old one; do not copy the old value
   (as a repo secret it was readable by every workflow). Only the `start-vm` job (in `osworld-vm-start.yml`) reads it, after Approve. Its step
   "Check the runner token and remove leftover runners" runs before the VM starts: it lists the runners and asks for a
   registration token (dropped unread), so an expired token, or one without Administration write, fails there and
   the VM is never started. It deletes the old lasting runner and this VM's offline leftovers; then the runner step
   mints the one-job runner. This cleanup is safe only because one benchmark run is on the VM at a time. `stop-vm` and
   the task or image jobs (`bench`, `osworld_v2`, `waa`, `waa_image`) never see the token. A runner whose job never started stays registered, offline, and the next run's
   `start-vm` tries to remove it.

3. The sign-in is trusted for this repository's `main` branch and for jobs written in `osworld-vm-start.yml` or
   `osworld-vm-stop.yml` only, so the workflows can only be run from `main`. Its service account
   `operon-osworld-ci` can only get, start, stop, change the metadata of and read the serial console of
   `operon-osworld`. If the VM has another name or zone, set the repo variables `OSWORLD_VM_NAME` and
   `OSWORLD_GCP_ZONE` (and `GCP_PROJECT_ID` for another project).

4. The model keys `GEMINI_API_KEY`, `ANTHROPIC_API_KEY` and `OPENAI_API_KEY` are secrets of the `paid-runs`
   GitHub environment (KAN-282), not repo secrets. `benchmark.yml` passes each key to the called workflow by name (a
   reusable workflow gets an empty value otherwise); the value comes from the environment of the called job. The job `start-vm` and the job on the VM
   (`bench`, `osworld_v2`, `waa` or `waa_image`) wait for Vickey's Approve
   on that environment at the same time, so one click approves both (KAN-471). The VM bills about $0.20 an hour from the
   click, and the job on the VM starts as soon as the runner is online. If the start fails, the machine is stopped and
   the run cancels itself; in a `benchmark.yml` batch the waiting job is not cancelled, so cancel the run by hand (GitHub
   gives up after 24 hours). A key reaches the run
   as an environment variable of the job; it is not written to the VM's disk by the workflow.
   A `model` run uses `ANTHROPIC_API_KEY` (Claude) or `OPENAI_API_KEY` (GPT); each reaches
   only a run of that provider's model, never a Gemini or grounding run.

The first run also installs everything on the VM (`start-vm` waits up to 15 minutes for the runner), creates the
two Python environments (`~/osw-venv`, Python 3.11 with OSWorld's requirements, which pin `torch` below Python 3.14;
`~/operon-venv`, Python 3.14 with Operon) and downloads the image, so it takes a few minutes longer.

The task VM OSWorld starts inside `operon-osworld` keeps OSWorld's default size (4 GB, 4 cores), so scores stay
comparable with earlier runs. `operon-osworld` has 16 GB and an 8 GB swap file.

### Paid-runs environment setup

Done once in GitHub (Settings, Environments), by Vickey (KAN-282). Order: steps 1-6 BEFORE this PR merges (if it
merges first, GitHub creates `paid-runs` on the first run with no reviewer, and the repo keys are still there), then
merge, then step 7.

1. Create the environment `paid-runs`.
2. Required reviewers: Vickey.
3. Untick "Allow administrators to bypass configured protection rules".
4. Leave "Prevent self-review" off: agents start runs as her account (until agents move to their own account, KAN-343), so it would lock her out.
5. Deployment branches and tags: Selected branches and tags, `main` only.
6. Add `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` and `RUNNER_ADMIN_TOKEN` as environment secrets (for
   `RUNNER_ADMIN_TOKEN` make a new token and revoke the old one; do not copy the old value). Add `HF_TOKEN` there too:
   a read-only Hugging Face token for the gated OSWorld 2.0 tasks, used by the download step of an `osworld-v2` run (below). It is never a repo secret.
7. After the merge, delete the four repo secrets: while they exist, any job without the environment can read them.
8. Check the gate at $0 with `gate-dryrun.yml` ("Check the paid-run Approve gate"). No model call and no machine start. No job written in that file checks out
   code (real mode's OSWorld dry run checks out the default branch in its free settings check).
   Only Vickey starts the check; agents do not.
   - Before the merge: create both test environments first, then start the workflow (if a job names an environment that
     does not exist yet, GitHub creates it without protection). `dryrun-gate`: required reviewer Vickey, no branch
     rule, secret `DRYRUN_KEY` with any dummy value. `dryrun-main-only`: required reviewer Vickey, deployment
     branches `main` only, secret `DRYRUN_KEY`. Then start "Check the paid-run Approve gate" by hand (`workflow_dispatch`, target
     `test`) from a branch that is not `main`, and Approve `direct`, `by-name` and `not-passed`.
   - `main-only` must be refused by its branch rule, so a run from a branch that is not `main` ends with a red
     `main-only` job by design. Read the `report` job: it is green when everything held, and its summary names who
     approved, with a table of every job and when it started and finished. If `main-only` asks for your Approve, the
     branch rule is missing: Reject it, and the report will fail (expected); fix the environment, then start the
     workflow again by hand. Do not use "Re-run" on the old run: its approvals history keeps the old Reject (and an
     old Approve), so it stays red or can show a stale approval.
   - A red `not-passed` (a key arrived although it was not passed) means GitHub behaves differently from the KAN-282
     lesson in `.github/CLAUDE.md`, not that the Approve gate failed; tell Claude.
   - After the check, keep or delete the two test environments as you like. If you delete them and start the workflow
     again by hand, GitHub recreates them unprotected and the report goes red.
   - After the merge and step 7: start "Check the paid-run Approve gate" by hand with target `real`, from main, and Approve the
     waiting jobs. It runs the OSWorld workflow with `dry_run` true (the free `check` job, then `start-vm` after
     Approve: it checks the keys, signs in to Google Cloud and reads the VM's status, and starts nothing; `stop-vm` signs in
     the same way and stops nothing) and `grounding.yml`'s separate `dry-run` job (it checks the key and stops), and checks that a job outside `paid-runs` has none of the three model keys and that the `RUNNER_ADMIN_TOKEN` and `HF_TOKEN`
     repo secrets are not set (true or false only), which shows the repo secrets are gone.

   What this does not prove:
   - That the paid grounding job has the environment: real mode runs `grounding.yml`'s separate `dry-run` job, not the
     paid `grounding` job. Only the offline test shows the paid job has `paid-runs`.
   - How `paid-runs` itself is set up: test mode proves GitHub's mechanism on the throwaway environments.
   - That a key is valid: the checks show it is non-empty, not that it works.
   - The main-only rule on `paid-runs` itself (real mode runs on main, so it never meets the rule).
   - The admin-bypass and self-review settings.
   - The `benchmark.yml` path.
   - OSWorld's `bench` job: a dry run skips it.
   - That the VM can be started or stopped: a dry run only reads its status.
   - The Anthropic and OpenAI keys inside `paid-runs` (a dry run uses the default model).
   - That the runner token is in `paid-runs` and works: a dry run skips that check (only a real run shows it).
     The job outside the environment asks whether the `RUNNER_ADMIN_TOKEN` and `HF_TOKEN` repo secrets are set (true
     or false only) and fails when one is, so it does show those repo secrets are deleted.
   - That `HF_TOKEN` is in `paid-runs` and works: only the download step of an
     `osworld-v2` run shows it.
   - That an agent's token could not approve through the API: the no-approve rule covers that.
   - That `RUNNER_ADMIN_TOKEN` (a `paid-runs` environment secret with Administration write) cannot change the `paid-runs` settings: only the
     no-change rule covers that.

   Do not start real mode while a paid OSWorld run is queued: both use the shared VM lock, which can cancel the queued
   one. If `main-only` is left waiting, the report never runs, so Approve or Reject every waiting job.

The first real approved run (with Vickey's OK for its cost) should go through the paid-run workflow (`benchmark.yml`)
and confirm the "Check the secrets" step passes, which shows the keys arrive. A run left waiting holds its queue for
up to 30 days, so Reject the runs you do not want.

A hand start of `grounding.yml`, `benchmark.yml`, `mind2web.yml`, `webarena.yml`, `webgames.yml`, `vpi-bench.yml`, `osworld-bench.yml`, `osworld-v2-bench.yml`, `waa-bench.yml`, `osworld-full-bench.yml`, `sanity.yml` or `run-room-live.yml` from a branch is now blocked (the environment accepts `main` only). To test a branch, use
a batch cell `grounding ref=<branch>` or `grounding pr=<n>`. A batch needs one Approve click per OSWorld cell,
and its cells run one after another.

## Browser benchmarks on the same VM (KAN-717)

Nothing uses this yet: the browser benchmarks still run on GitHub's machines until their workflows move (KAN-719 to
KAN-722).

- **Setup.** `scripts/osworld-vm/setup-bench.sh` installs uv, Operon from `uv.lock`, Chromium and a pinned static ffmpeg
  under `~/operon-bench` (uv's Pythons and the download caches too), with no admin rights. It does not touch `~/operon-venv`, which OSWorld and the sanity test use.
  Later steps of the job find `uv`, `python` and `ffmpeg` on PATH, and `uv run` uses that venv. Call it before any step
  that holds a model key.
- **Disk.** It refuses to start with less than 10 GB free and says how much there is; a workflow that needs more sets
  `BENCH_MIN_FREE_GB`.
- **Cleanup.** `scripts/osworld-vm/cleanup-bench.sh <benchmark>` removes that benchmark's containers, networks and images
  by name, in an `if: always()` step. It cannot be given an image name, so it never removes OSWorld's or Windows Agent
  Arena's, and it never prunes. For VPI-Bench it also removes the Buildx builder and its layers.
- **Free check.** `bench-setup-free.yml` runs the setup on Debian 12 with the VM's packages and a user without root, then
  the scripted browser tasks, and checks their videos are H.264.

## One part of OSWorld's full list on the same VM (KAN-524)

Start it by hand only: Actions > **Run OSWorld full list, one part (own VM)** (`osworld-full-bench.yml`) > Run workflow.
It spends model credits, so it needs Vickey's OK for that run and its cost. It runs the default branch. What the list,
the parts and a score are is in `docs/benchmarks-reference.md`, "OSWorld full list".

- **Inputs.** `part` (`k/n`, `n` at most 24), `resume_run_ids`, `limit` (default 5; 0 = all of the part),
  `max_cost_usd` (default 2), `max_minutes` (default 840, 45 to 870), `max_steps` (50, 1 to 200), `model` (`gemini` for Gemini),
  `gemini_model`, `done_check`, `exact_task`, `machines` (default 1), `tasks` (default empty). No `only` and no hybrid;
  `tasks` picks a list.
- **Chosen list (KAN-698).** `tasks` takes task ids separated by spaces, each whole or its first 8 or more characters
  (lowercase, no commas or new lines). Leave `part` at 1/4 and `machines` at 1, and set `limit` to 0 (it starts at 5).
  The tasks run in the list's order, not the typed one. To resume, give the same list and the earlier run ids. The
  dashboard shows the run's own result and never counts it toward OSWorld-Verified.
- **Resume.** Give `resume_run_ids` the ids of the earlier runs of this workflow: tasks with a score in them are not run
  again. The free `earlier` job takes their `osworld-report-full` artifacts (kept 90 days), and stops the run before the
  VM starts if an id is not a run of this workflow on the default branch, or a report is missing or expired. The free
  `check` job then stops it if the runs differ in model, `gemini_model`, done check, step limit, list or OSWorld commit,
  or nothing is left to run.
- **No re-runs.** A re-run keeps the old inputs and would pay again for scored tasks, so none starts the VM or calls a
  model: "Re-run all jobs" is refused by the `earlier` job, and `start-vm` and `bench` are skipped in every attempt
  after the first (`stop-vm` still runs, in case the VM was left up). This also holds for a failed `start-vm`: start a
  new run, and put the old run's id in `resume_run_ids` only if it ran tasks.
- **A late start of `bench`.** Google stops the VM 1020 minutes after it starts (`max_run_duration` in
  `infra/gcp/main.tf`). Just before the first model call the `bench` job lowers `max_minutes` to 1020 - 90 - the VM's
  uptime in minutes when that is less, with a notice; under 45 minutes left it stops with an error and no task is run.
- **Cost.** The cap is checked between tasks, so a run can pass it by the task in progress: type a lower number than
  the real ceiling.
- **On the VM.** `scripts/osworld-vm/setup-full.sh` runs `setup.sh`, then puts `~/OSWorld-full` at the OSWorld commit of
  `evals/osworld_full.json`. `~/OSWorld`, the 25-task run's checkout, is not touched. No videos.
  The VM's disk keeps the checkout; a first download is retried (`scripts/fetch-commit.sh`, KAN-679).
- **Several machines (KAN-579).** `machines` 2, 4 or 8 splits the whole list between that many free GitHub runners
  (`ubuntu-latest`, set up by `scripts/osworld-vm/setup-runner.sh`, then `setup-full.sh`). The free `osworld-source` job
  hands them OSWorld's code from the saved copy (KAN-679; on these fresh runners it fills `~/OSWorld` too), so they need
  no download from GitHub for it. No VM is started, so there is no
  VM cost; leave `part` at 1/4. `limit` and `max_cost_usd` are for the whole run: the free `check` job shares them out,
  and each part may pass its share by the task in progress, so N machines can pass the cap by up to N tasks. One Approve
  covers the parts. Each part starts no task that might not end within 290 minutes (a hosted job ends at 360). A failed
  part does not stop the others. The free `join` job merges this run's parts into the `osworld-full-joined` artifact (not
  the resumed reports: use `merge` for those) and says `PARTIAL` while tasks are missing. `resume_run_ids` takes split
  runs too, and stops if a part that started its tasks has no report. `dry_run` stops after the free plan.
- **Dashboard.** `dashboard-data.yml` imports each run (each part of a split run) as "OSWorld full", flagged as partial. On the Results tab the
  parts add up to the OSWorld-Verified score.

## OSWorld 2.0 on the same VM (KAN-497)

Start it by hand only: Actions > **Run OSWorld 2.0 test tasks (own VM)** (`osworld-v2-bench.yml`) > Run workflow. It
spends model credits, so it needs Vickey's OK for that run and its cost. It runs the default branch.

- **Task list.** `evals/osworld_v2_subset.json` names the tasks by number and sha256. It holds the first five of the 17
  tasks that can run on our setup (Actions run 51591832900, 2026-12-24), picked by the written rule. An empty list
  (or an `only` that matches nothing) stops the run before the VM starts.
- **Approve.** One click, as for OSWorld: it approves the VM start and the task job together.
- **Inputs.** `limit`, `only` (a task number, or the start of one), `model` / `gemini_model`, `done_check`, `max_cost_usd`, `max_task_cost_usd`
  (default 2) and `max_steps` (150, 1 to 200; OSWorld and WAA keep 50). Vision only: there is no hybrid. In this workflow and in
  `waa-bench.yml`, `model` is `gemini` for Gemini (the default); in `osworld-bench.yml` it is empty.
- **Cost.** Each task's Operon is stopped at `max_task_cost_usd`, and a task starts only while `max_cost_usd` can still
  cover it, so the default of 2 and 2 covers one task. The OSWorld 2.0 paper is quoted as $2.40 to $75 per task
  depending on the model (not checked here). A task stopped by its cap has status `cost_capped`, and when it did not
  pass, its failure cause reads "other" on the dashboard's cause chart. The VM time comes on top: the job allows about 130 minutes a task.
- **What happens on the VM.** `scripts/osworld-vm/setup-v2.sh` installs OSWorld-V2 at the pinned commit with its locked
  dependencies, Operon, and the public VM image (about 15 GB to download once; it needs about 60 GB free, and 16 GB free
  before every run: up to 6 GB of task files and 10 GB for the task machine). Installing that lock is tried up to 4 times, because the ffmpeg download in it, from
  johnvansickle.com, now and then fails. After a failed try the script puts a backup address (the same file on Hugging
  Face, with the same checksum, KAN-525) ahead of that one and puts OSWorld-V2's file back once the install works.
  The run after a rescued one downloads ffmpeg once more, because uv sees a changed file time.
  OSWorld's lock, installed with no extras, brings
  `opencv-python`, which needs a graphics library that nothing in the VM's package list brings, so the script installs the same version of the headless
  build instead. It loads OSWorld 2.0's desktop code and Operon before the image, so a machine that cannot run them
  stops there. The download step
  holds `HF_TOKEN` and no model key. The run step holds the model keys and no `HF_TOKEN`. A last step deletes the task
  files, stops a run process still alive and removes the desktop containers with the volumes attached to them, also after
  a failure or a cancel. While it runs, the runner also removes the unused, unnamed volumes that a task's desktop left
  behind (OSWorld drops a container without its volumes after a failed start or a setup retry).
- **What leaves the VM.** The report `osworld-report-v2`: task numbers, scores, costs, step counts, seconds and fixed
  words, including the type of an error (such as `ImportError`; an unknown type reads `other`). No task text, screenshot, log, trajectory or video. So a failed task cannot be looked into from the run alone.
- **Dashboard.** `dashboard-data.yml` imports it as its own "OSWorld 2.0" environment, separate from OSWorld-Verified. Such
  a report is refused in another benchmark's artifact, and the `osworld-report-v2` artifact gives no other report.

Limits to know:

- Task code and the model keys run as the same user on the VM, so code in a task could read the keys from the run step's
  processes. The task files are pinned by hash to the released ones and checked, not sandboxed.
- Google stops the VM 17 hours (1020 minutes) after it starts (`max_run_duration` in `infra/gcp/main.tf`). A task is
  given 130 minutes, so at most 6 tasks fit in one run: the job's `30 + 130 * tasks + 90` minutes plus 60 for the second
  Approve. A longer run is refused before the VM starts, by the free `check` job in `osworld-v2-bench.yml`. A longer
  list has to be run in parts with `only`.
- The public report is rewritten while the run goes on (`complete: false` until the end), so a cancelled run keeps the
  finished scores and the spend, the running task's included as far as its usage files show it.
- If the runner itself is killed, a volume left by an earlier failed start or setup retry can stay on the VM's disk.
- The first run on the VM (Actions run 51616229675, 2026-12-24) ended in an error before any model call, most likely
  because of that library (not confirmed on the VM), KAN-512. A run in which every task broke down (an
  error, or a reason that is not the model's, such as a refused API key) is marked failed, and the dashboard flags it
  "no score", so it is never a result or a baseline.

## Windows Agent Arena on the same VM (KAN-184)

**Run Windows Agent Arena test tasks (own VM)** (`waa-bench.yml`) runs Windows Agent Arena (WAA) on `operon-osworld`,
started by hand only. It reuses everything above: the one-job runner, the stop, and the `paid-runs` Approve on every job
on the VM. The start and stop are the shared `osworld-vm-start.yml` and `osworld-vm-stop.yml`.

- `task=build-image`, once: `scripts/waa-vm/waa.sh build-image` downloads Microsoft's Windows 11 Enterprise
  evaluation ISO (URL, size and sha256 pinned in the script; a mismatch deletes it and stops), then runs WAA's own
  container (`windowsarena/winarena`, pinned by digest) with `--prepare-image true` to install Windows and WAA's apps
  into `~/waa-data/golden` (4 cores, 8 GB; upstream says about 20 minutes, not measured here). No model key reaches this
  job. A failed build leaves an earlier golden image as it was.
- `task=run`: `waa.sh start` copies the golden image (WAA's reset closes apps but does not revert the disk), boots
  it in WAA's container and waits for WAA's server; `waa.sh run` installs Operon (Python 3.14, by uv) into
  `~/waa-operon` inside the container and runs `python -m evals.waa` there with the workflow's limit, only, cost cap,
  step cap and model inputs. The report is the `waa-report` artifact. Vision only: there is no hybrid.
- `evals.waa` changes two tasks. For 7b6c7e24 (cookies), tab URLs go on the Chrome launch (Chrome 136+ blocks the debug
  port), and Chrome is closed before cookie scoring (it locks the cookie file while open). For 91A30BE9 (Clock), setup
  waits up to about 5 minutes for Clock's first-start update. WAA's files are not edited.
- The ISO is Microsoft's 90-day evaluation: about 90 days after the build, Windows in the golden image (and every copy)
  starts shutting itself down. `waa.sh start` refuses an image built more than 85 days ago, before any model call, so
  rebuild with `task=build-image` before then (not checked how WAA's tasks behave near the end of the trial).
- A failed or stopped build leaves nothing behind: `waa.sh cleanup` deletes `golden.new`, the ISO and the run copy.
- During the build, `waa.sh` takes a screenshot of the Windows VM every 10 minutes (QEMU's `screendump`); a failed build
  uploads them as the artifact `waa-build-screens` (14 days; also when the job's time limit cancels it), with
  `qmp.log` (QEMU's replies, or the error if QMP could not be reached) and `shots.log` (each `docker exec`'s own output and
  exit status). WAA's pinned LibreOffice links all return 404 (checked 2026-12-21), so the build
  mounts a `tools_config.json` that points LibreOffice 24.8.2 at The Document Foundation's archive.
- WAA's setup installs `pywinauto` unpinned, which pulls the newest `pywin32`. pywin32 312 no longer bundles
  `mfc140u.dll` and the bare Windows has no MFC runtime, so the server crashed on `import win32ui` (server.log of run
  51339960890). The build mounts a copy of WAA's `server/requirements.txt` with any pywin32 entry dropped and
  `pywin32==311` added at the end (`PYWIN32_PIN` in `waa.sh`); setup installs that file after pywinauto, so 311
  replaces 312.
- Each screenshot is followed by a probe line in `shots.log` (`<time> probe 20.20.20.21:5000 from operon-waa-build: curl
  exit N, http CODE`; curl exit 7 is refused, 28 timed out), and the first shot adds the container's `ip -br addr` and
  `ip route`. Once the build is past `DIAG_AFTER` seconds (default 3600) and the probe still is not http 200, `waa.sh`
  runs `windows_diag` one time: it starts a small receiver in the container (port 8099, six paths, 5 MB limit, stops
  after 10 minutes) and types three PowerShell commands into Windows' Run box through QMP (Esc first, to close a box or dialog an earlier try left open, then Win+R and a wait of `DIAG_RUN_WAIT`, 8 s, for the box). The first command posts WAA's setup
  log `C:\oem\ps_script_log.txt` (read with `Get-Content`, because install.bat still has it open for writing), `netstat -ano`
  and the state of WAA's `WindowsArena_OnLogon` task (last run time and result), which land in the `waa-build-screens` artifact as
  `diag-log.txt`, `diag-net.txt` and `diag-task.txt` (plus `diag-receiver.log`, the receiver's own output: a listening line, then one line per request), next to a last screenshot and a `shots.log` line listing which of
  them arrived. The second posts the server's log `C:\oem\server.log` and the logon task's
  `WindowsArena_OnLogon_Log.txt` (`diag-srv.txt`, `diag-tasklog.txt`; `[]` when the file is missing). The third posts which
  `python` a PowerShell with the profile runs and the python processes (`diag-py.txt`), then starts the
  `WindowsArena_OnLogon` task again, so the next screenshots and probes show whether a second start answers. That
  PowerShell is started with `-ep Bypass`, as the logon task is, so the profile loads. Keys are typed with a pause of at least 60 ms each plus `DIAG_KEY_DELAY`, so QEMU's key queue (it drops events
  past 1024) never fills. If `diag-task.txt` is still missing at the next shot, the commands are typed once more (once only).
  If the server is still silent `GIVE_UP_AFTER_DIAG` seconds (default 1500) after `DIAG_AFTER`, `waa.sh`
  writes `build-shots/gave-up`, removes the build container and fails the job (if the container cannot be removed, the
  marker is taken back and screenshots go on until the 170-minute limit stops it): a failed build ends at about 85 minutes (about 90 if the commands are typed twice)
  instead of 170, about $0.30 of VM time instead of about $0.60 (at about $0.20 an hour; estimated, not measured). It never
  gives up once the server has answered (an http 200 probe, or the "Server is ready to use" line in the container's log).
  Where the diagnostics ran, `shots.log` and every `diag-*.txt` are also printed in the job log (the last `DIAG_PRINT_LINES`
  lines of each, default 400; the whole files are in `waa-build-screens`), and the build is
  never installed: even if it then finishes, the job fails, `golden.new` is not swapped in and an earlier golden image
  stays. A path posted again by the second try is kept as `diag-<name>-2.txt`.
  What this costs: a good build whose server first answers later than about 85 minutes is now stopped (setup had finished
  at about 43 minutes in run 51085641610, so the margin is about 2x), and keys are typed into Windows at 60 minutes, so a
  setup that is still installing could be disturbed.
  Not checked on a real build yet. `waa.sh start` runs the same diagnostics when
  its wait runs out with the container still up, so `waa-start-screens` also holds the `diag-*.txt` files.
- WAA's setup skips a failed download without saying so, so before the ISO is downloaded `waa.sh build-image` checks
  every mirror of every tool in that `tools_config.json` from the VM (one line per mirror, ok or dead) and stops, naming
  the tool, if one has no working mirror.
- `waa.sh start` does the same for a Windows VM that never answers: it mounts `~/waa-data/run-shots`, takes one
  screenshot right before it gives up (container still running) and the `waa` job uploads them as `waa-start-screens`.
  `cleanup` keeps both screenshot folders; the next build or start empties its own at the very beginning.
- No port of WAA's container is published; its server is reached from inside the container only.
- Disk: the WAA image is 17 GB to download and the golden image is a 30 GB disk that takes 17 GB (run 52899424021),
  next to OSWorld's files on the 150 GB disk. The script checks free space before each step: a run asks for 25 GB (its
  copy of the image plus about 8 GB to write, an estimate), a build for 45 GB (an estimate).
- When the ISO link moves: the Evaluation Center page (`https://www.microsoft.com/en-us/evalcenter/download-windows-11-enterprise`,
  "64-bit edition (en-US)") gives the new file; update `ISO_URL`, `ISO_SIZE` and `ISO_SHA256` together in a PR.

## When a run fails

- `stop-vm` prints the last 60 lines of the VM's memory log (`free -m` and the five biggest processes, every
  30 s) on the run's summary page when no job on the VM (`bench`, `osworld_v2`, `waa_image` or `waa`) succeeded: a run that froze or was killed for memory
  shows it there. The same log is on the serial console:
  `gcloud compute instances get-serial-port-output operon-osworld --zone us-central1-a | grep operon-memlog`.
- If a run never reaches `stop-vm`, the VM still stops: it powers itself off after 20 minutes with no runner, and
  Google Cloud stops it after 17 hours running whatever happens.

## Notes

- The runner label is different every run and is used by its one job only, and the runner is gone when that job
  ends; there is no lasting `operon-osworld` runner and no label for another workflow to ask for. If the job never starts, the runner stays
  registered, offline and unusable, until the next run's `start-vm` tries to remove it.
- A self-hosted runner trusts the code it runs: never point a workflow that runs on pull requests at the VM.
- Cost: about $0.20 an hour while a run is going (n2-standard-4 and its address); the 150 GB disk about $15 a
  month while the VM is stopped. A stopped VM bills nothing else.
- The VM has no Google identity of its own and its firewall lets nothing in; it reaches out only (GitHub, Docker
  Hub, PyPI, the model APIs).
