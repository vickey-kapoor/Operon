# Infrastructure

Moved here word for word from `docs/CLAUDE-CODE-REFERENCE.md`, so it is read when needed instead of loading every session. The "Paid workflow"
and "Codex review" rows stay there. This file holds no secrets. The name starts with `CLAUDE.` on purpose: the gate rates such files `risky`, as it does the other rules files.

| What | Where / how |
|---|---|
| Jira | Project **KAN**, board 1. One open epic, KAN-380 "Operon open work": every open story sits under it, and the older epics are closed (Vickey, 2026-12-18). Everything not Done is on the board; Done stories and epics go to the Backlog. |
| Confluence | Space **OPERON**, home page 295140 (hand-written TOC). |
| GitHub | `vickey-kapoor/Operon`. API keys (Gemini, Anthropic, OpenAI) and `RUNNER_ADMIN_TOKEN` (OSWorld start-vm only) are secrets of the `paid-runs` environment: every paid run waits for Vickey's Approve (KAN-282). `HF_TOKEN` there is a read-only Hugging Face token for the gated OSWorld 2.0 tasks, used by `osworld-v2-tasks.yml` ($0) and by the download step of a paid `osworld-v2` run; both wait for Approve. Actions: approval required for all external contributors. |
| Paid batches | Started by hand with `cells` (Actions > Run Operon on test tasks (paid) > Run workflow). The nightly queue (`evals/nightly-queue.txt`) was removed 2026-11-18; it stays in git history. Older batch log: project file `bench-queue/queue.md`. |
| OSWorld | `osworld-bench.yml` "Run OSWorld test tasks (own VM)": started by hand or as a batch cell (always the default branch), runs on the Google Cloud VM `operon-osworld` (KAN-224), report artifact `osworld-report` (imported to the dashboard by `dashboard-data.yml`, KAN-287). OSWorld 2.0 (`osworld-v2-bench.yml`) and Windows Agent Arena (`waa-bench.yml`) are started by hand only (never a batch cell), report artifacts `osworld-report-v2` and `waa-report`. One part of the full list (`osworld-full-bench.yml`, KAN-524) is also started by hand only, report artifact `osworld-report-full` (kept 90 days). All four share `osworld-vm-start.yml` and `osworld-vm-stop.yml`. |
| Azure Windows VM | `operon-desktop` (westus2, resource group `operon-bench`), no workflow uses it now (it was the one-job desktop bench runner, KAN-195); logged in via OIDC. Clean snapshot `operon-desktop-clean` (manual restore point; `az snapshot create` needs `-l westus2`). |
| Google Cloud | Project `propane-cubist-479515-c5`, VM `operon-osworld` (us-central1-a, n2-standard-4, made by Terraform in `infra/gcp`, see `infra/gcp/README.md`): the OSWorld runner (a one-job runner minted per run, label `operon-osworld-<run>-<attempt>-<random>`, delivered through the metadata key `operon-jit-script`; needs the `paid-runs` environment secret `RUNNER_ADMIN_TOKEN` (only start-vm reads it; the next run's `start-vm` job (`jit-runner.sh cleanup`) tries to remove a one-job runner whose job never started) and repo variables `GCP_WORKLOAD_IDENTITY_PROVIDER`, `GCP_SERVICE_ACCOUNT`; KAN-195, KAN-224). The workflow signs in with OIDC as `operon-osworld-ci`. |
| Azure Linux VM | `operon-linux` was deleted; the OSWorld runner moved to Google Cloud (KAN-224). |
| Deallocate after runs | `az vm deallocate -g operon-bench -n operon-desktop`; the OSWorld VM: `gcloud compute instances stop operon-osworld --zone us-central1-a --project propane-cubist-479515-c5`. Workflows stop their VMs on their own; check by hand after manual work. |
| PC verifier | Windows standard account `operon-verifier` on Vickey's PC (KAN-379): holds the operon-verifier app's key, and the Task Scheduler task "Operon PC verifier" runs `scripts/run_pc_verifier.py` as it every 30 minutes to post the "Operon verifier" and "Operon top review" check runs. Set up with `scripts/setup-pc-verifier.ps1`; see `docs/verifier-app.md`. Those checks are optional: the gate merges an ordinary PR without them, and a failed or still-running run of either name still blocks. |
| Eval dashboard | Vercel project `operon-evals` (root `dashboard/`, don't move it), Neon Postgres. Pushes build nothing; the "Publish the eval site (daily, midnight Chicago)" workflow publishes `main` once a day, or now with its Run workflow button (secret `VERCEL_DEPLOY_HOOK_URL`, KAN-382). Dashboard reads through the read-only role `dashboard_ro` (`DASHBOARD_DATABASE_URL`). New tables need `GRANT SELECT ... TO dashboard_ro`. Never "Rotate Neon Secrets". Backfill via the "Save run results to dashboard" workflow. The Cost tab's monthly bill reads one key per month from Vercel Global Config (`GLOBAL_CONFIG`); real amounts never go in this repo. |
| Slack | Critical alerts only (cost cap, failed run, failed import). |
| PyPI | Package `operon-agent`: releases stopped on 2026-11-18 (the release workflow was removed); published versions stay on PyPI. |

## Benchmark VM runners

- The benchmark VM runners are one-job (JIT) runners
  minted per run (KAN-195, KAN-289), so nothing stays registered for such a workflow to use. A lasting runner on a VM
  started by hand could be handed an approved fork PR's job, so Settings > Actions > Runners should list none; delete
  an old `operon-desktop` one by hand if it is still listed. Before starting `operon-desktop` by hand, re-run
  `setup-runner.ps1` (no token) if it has not been re-run since KAN-195 (see `docs/azure-desktop-runner.md`). The
  runner token `RUNNER_ADMIN_TOKEN` lives only in the `paid-runs` environment, never as a repo secret; if the old repo
  secret still exists, delete it (the "Check the paid-run Approve gate" fails on purpose until then). `jit-runner.sh cleanup`
  removes the old `operon-osworld` runner at the next OSWorld run, and GitHub drops a runner offline for 14 days.
