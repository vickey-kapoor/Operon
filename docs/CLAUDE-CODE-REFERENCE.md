# Claude Code reference: standing rules and infrastructure

Context for any Claude Code session on this repo (cloud or terminal); `CLAUDE.md` imports this file, so it loads every
session. This is the one master copy of Vickey's standing rules: the claude.ai project "Improve Operon computer-use
agent" points here. When a rule changes, change this file in the same PR. Read `CLAUDE.md` first for commands,
architecture, invariants, the dev workflow and the full "Merging" rule; this file adds what lives outside the code.

Last updated: 2026-12-07. The repo is public: this file holds no secrets, emails or personal details (the Google Cloud project id is already public in `infra/`).
Keys live in GitHub secrets (the model keys and the runner token in the `paid-runs` environment), `~/.operon` and a
local `.env`.

## Standing rules (Vickey)

### Who does what
- Be a senior engineering partner on Operon. Bring direction, improvements and computer-use research with the prep
  done, then brainstorm. Goal (2026-11-28): beat 44.4% FULL PASS on OSWorld 2.0.
- Every code change follows the pipeline skill (`.claude/skills/pipeline/SKILL.md`): Opus plans, Haiku scans, Sonnet codes, a fresh Opus verifies. Never open a PR with failing tests.
- **Reviews are not verification**: every PR needs a real $0 end-to-end check with a run link before Vickey is asked to merge.
- **Fix every review note** (Codex, verifier, Fable), optional and cosmetic ones too, and get a clean re-review before
  asking her to merge. No follow-up stories for them. Reply on each finding: fixed and how, or not fixed and why.
- Codex reviews every PR: at most 3 rounds, then ask Vickey. A `risky` or `needs-vickey` PR also gets one Fable 5.2
  review in a fresh session, once, at the end, on the final commit (the gate needs its `operon-top-review` marker). The
  Codex review after a Fable fix commit does not count toward the 3.
- Never drop or change a step of an approved plan without asking; if a run or step can't go as planned, stop and ask with options and a cost estimate.
- One story at a time; a story waiting only on her "merge" does not count. Bugs are filed in Jira with the `tech-debt` label, before new work.
- Dependabot PRs are handled without asking her; `needs-vickey` ones wait for her "merge", asked once for all together.
- Official benchmark graders only, no home-made judge. Experimental features ship behind an env flag, default off.

### Approvals
- Only work on Jira stories she approved: her own "Approved" comment, or the `pre-approved` label below. Never approved
  by chat. Claude never types "Approved" for her. A `tech-debt` label only files a bug; it does not approve the story.
- A `needs-vickey` PR merges only on her word "merge" for that PR. Never enable GitHub's own auto-merge (off repo-wide).
- "pause" stops all auto-work (an open `auto-work-paused` issue stops every merge); "resume" restarts it.
- Never close or resolve a thread without her OK, and confirm nothing was skipped.
- Before any permission prompt, tell her what it asks and why.
- `pre-approved` (KAN-220): Claude may add this label only to a bug fix, a test or a docs fix that is small (one or two
  files), free (no model calls, no paid run), has no `decision` or `paid-run` label, and touches no `needs-vickey` or
  `risky` file. Never add it to a story she commented on, or back after she removed it. Her latest comment being
  anything but "Approved" stops it. If the PR comes out anything but `low-risk`, hold it until she writes "merge".

### Merging and PRs
- Every PR can merge itself, but no paid run without her explicit OK (2026-11-26). Full rule: "Merging" in `CLAUDE.md`;
  follow it exactly. In short: checks green, Codex answered, a "Real check:" line whose link is a successful run or job
  of the head commit (it must cost $0), and the verifier marker on the head. `needs-vickey` PRs (workflow and action
  files except the five non-paid workflows, paid-run machinery, cost and model settings, the merge check, `infra/**`,
  Claude settings) wait for her "merge". The rules files, safe skill files and this file are only `risky`.
- **Never approve a fork PR's workflow runs while its "Fork PR workflow check" is red.** The check
  fails when a fork PR touches `.github/` (workflows, actions, CODEOWNERS); outside PRs must not
  change `.github/`. The benchmark VM runners are one-job (JIT) runners minted per run, so nothing
  stays registered for such a workflow to use (KAN-195). One-time steps after
  KAN-195 and KAN-289:
  1. `paid-runs` environment secret `RUNNER_ADMIN_TOKEN`: a fine-grained token for this repo only, Administration read and write; without it `start-vm` fails; make a NEW token for the environment and revoke the old one (do not copy the old value, a repo secret was readable by every workflow). After the merge, delete the repo secret `RUNNER_ADMIN_TOKEN` (until then the "Approve gate check" fails on purpose). The next run's `start-vm` job (`jit-runner.sh cleanup`) tries to remove a one-job runner whose job never started.
  2. Check that Settings > Actions > Runners lists no lasting runner. start-vm's `jit-runner.sh cleanup` removes the old `operon-osworld` one at the next OSWorld run; delete an old `operon-desktop` one by hand if it is still listed (no workflow removes it since KAN-287, and a lasting runner on a VM started by hand could be handed an approved fork PR's job). GitHub drops a runner that has been offline for 14 days, so it may already be gone. Before starting `operon-desktop` by hand, re-run `setup-runner.ps1` (no token) if it has not been re-run since KAN-195; it removes the old runner task and folder. The OSWorld VM
     `operon-osworld` (Google Cloud, KAN-224) unpacks the runner itself in its startup script.
- Multiple PRs a day are fine. `main` is protected: PR required, required checks, no force push.
- Commit subjects: `Fix:`/`Feat:`/`Docs:`/`CI:`/`Chore:`/`Refactor:`, one line, with the Jira key when there is one.

### Planning and scope
- Plans and docs go in Confluence (space OPERON), not Claude Docs. Every doc starts with a document control header:
  dates, approver, status, doc version. One short "Spec:" page per weekly initiative; bugs get none.
- Jira: a few short plain paragraphs like KAN-202, no headings; plain titles; every story under an epic. Start each Claude
  comment with "(from Claude)". No "deferred" stories: cancel with a comment, Done and label `cancelled`.
- Don't propose new in-house eval tasks or seasons without asking (see "Direction").

### Paid runs and budget
- No paid run (no `/bench` comment, no manual start of a paid workflow, no local run with a real model key, no PR whose own CI
  uses a model key) without her explicit OK for that run and its cost. A plain "ok" or an earlier "merge" is not enough.
- Name the run by cell when asking: "Gemini · OSWorld · 25 tasks · once, about $X", with month-to-date spend against the
  $100/month cap. One benchmark at a time. Paid runs are public benchmarks only (KAN-184): OSWorld
  (`osworld-bench.yml`) and ScreenSpot grounding (`grounding.yml`).
- Agents never approve a waiting `paid-runs` run, never change that environment, never add a model key as a repo secret.
- Never add a scheduled starter for paid runs.
- $0 extra cost: GitHub free runners only, no paid fallback. Free automation may break and be fixed forward; a paid run cannot be undone.
- Any local run that calls Gemini is a paid run. Keep tests on `GEMINI_API_KEY=fake-test-key`.
- Cloud: Google Cloud first. All infra through Terraform in a PR, no console clicks; she runs `terraform apply`.

### Working with Vickey
- Between weekly summaries (KAN-223), message her only when something needs her right away: main is broken and needs
  her, a paid run waits on her OK, work is stuck until she acts (a "merge", a decision, a question, a permission
  prompt), or something could cost money, leak a secret or open a security hole. A merged PR or a finished story waits
  for the summary. Always answer her own messages.
- Plain and short, everyday words: what happened, what it means, what she must do. Explain a problem first as a simple
  story. Name things fully ("the Operon CLI", not a bare command). Optimistic: upside first, caveats brief and last.
  Facts stay honest. Short, high-level replies; detail goes on the PR. Same in PRs, Jira and Confluence.
- Visuals are a published web page, not an image; update the same link when the flow changes.
- Commands for her to run: one per message, each broken down part by part (flags, what it changes, whether it costs
  money, expected output); destructive steps after the step that could fail.
- When she critiques a draft, check what she means and propose wording first; don't edit until she agrees.
- Her PC has 8 GB RAM: no heavy jobs, no local Docker; the desktop e2e container test stays off it. Cloud sessions never
  touch or sync her local repo; she updates it herself with `git pull`. Smart App Control can block
  `.venv\Scripts\pip.exe` and `operon.exe` there: use `.venv\Scripts\python.exe -m pip` and `-m operon.cli`.

## Infrastructure

| What | Where / how |
|---|---|
| Jira | Project **KAN**, board 1. Epics: KAN-7 (project), KAN-77 (architecture v2), KAN-113 (self-driving perception), KAN-139 (scaling stages), KAN-149 (audit). |
| Confluence | Space **OPERON**, home page 295140 (hand-written TOC). |
| GitHub | `vickey-kapoor/Operon`. API keys (Gemini, Anthropic, OpenAI) and `RUNNER_ADMIN_TOKEN` (OSWorld start-vm only) are secrets of the `paid-runs` environment: every paid run waits for Vickey's Approve (KAN-282). Actions: approval required for all external contributors. |
| Paid workflow | `benchmark.yml` "Run Operon on test tasks (paid)": manual dispatch (`cells`), `/bench grounding` or `/bench batch` PR comments. Paid runs are OSWorld and grounding only (KAN-184). Engines: `osworld-bench.yml`, `grounding.yml`. Syntax in `evals/CLAUDE.md`. |
| Paid batches | Started by hand with `cells` (Actions > Run Operon on test tasks (paid) > Run workflow). The nightly queue (`evals/nightly-queue.txt`) was removed 2026-11-18; it stays in git history. Older batch log: project file `bench-queue/queue.md`. |
| OSWorld | `osworld-bench.yml` "Run OSWorld test tasks (own VM)": started by hand or as a batch cell (always the default branch), runs on the Google Cloud VM `operon-osworld` (KAN-224), report artifact `osworld-report` (imported to the dashboard by `dashboard-data.yml`, KAN-287). |
| Azure Windows VM | `operon-desktop` (westus2, resource group `operon-bench`), no workflow uses it now (it was the one-job desktop bench runner, KAN-195); logged in via OIDC. Clean snapshot `operon-desktop-clean` (manual restore point; `az snapshot create` needs `-l westus2`). |
| Google Cloud | Project `propane-cubist-479515-c5`, VM `operon-osworld` (us-central1-a, n2-standard-4, made by Terraform in `infra/gcp`, see `infra/gcp/README.md`): the OSWorld runner (a one-job runner minted per run, label `operon-osworld-<run>-<attempt>-<random>`, delivered through the metadata key `operon-jit-script`; needs the `paid-runs` environment secret `RUNNER_ADMIN_TOKEN` (only start-vm reads it; the next run's `start-vm` job (`jit-runner.sh cleanup`) tries to remove a one-job runner whose job never started) and repo variables `GCP_WORKLOAD_IDENTITY_PROVIDER`, `GCP_SERVICE_ACCOUNT`; KAN-195, KAN-224). The workflow signs in with OIDC as `operon-osworld-ci`. |
| Azure Linux VM | `operon-linux` was deleted; the OSWorld runner moved to Google Cloud (KAN-224). `operon cloud open` still points at it (separate story). |
| Deallocate after runs | `az vm deallocate -g operon-bench -n operon-desktop`; the OSWorld VM: `gcloud compute instances stop operon-osworld --zone us-central1-a --project propane-cubist-479515-c5`. Workflows stop their VMs on their own; check by hand after manual work. |
| Eval dashboard | Vercel project `operon-evals` (root `dashboard/`, don't move it), Neon Postgres. Dashboard reads through the read-only role `dashboard_ro` (`DASHBOARD_DATABASE_URL`). New tables need `GRANT SELECT ... TO dashboard_ro`. Never "Rotate Neon Secrets". Backfill via the "Save run results to dashboard" workflow. |
| Slack | Critical alerts only (cost cap, failed run, failed import). |
| PyPI | Package `operon-agent`: releases stopped on 2026-11-18 (the release workflow was removed); published versions stay on PyPI. |

## Direction (not scheduled)
Later Operon is measured only on public benchmarks (OSWorld and similar) and we stop writing our own evals. Then fold
`osworld-bench.yml` into `benchmark.yml` as the main entry point; until she schedules that, OSWorld stays a separate manual workflow.
Open items and current state live in Jira, not here.
