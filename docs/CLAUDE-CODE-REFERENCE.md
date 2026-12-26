# Claude Code reference: standing rules and infrastructure

Context for any Claude Code session on this repo (cloud or terminal); `CLAUDE.md` imports this file, so it loads every
session. This is the master copy of Vickey's standing rules (the merge rules in `CLAUDE.md`, the pipeline skill and
the gate win if they differ): the claude.ai project "Improve Operon computer-use agent" points here. When a rule
changes, change this file in the same PR. Open items and current state live in Jira, not here. Read `CLAUDE.md` first
for commands, architecture, invariants, the dev workflow and the full "Merging" rule; this file adds what lives
outside the code.

Last updated: 2026-12-26. The repo is public: this file holds no secrets, emails or personal details (the Google Cloud
project id and similar names are already public in the repo). Keys live in GitHub secrets (the model keys and the
runner token in the `paid-runs` environment, plus `HF_TOKEN`, a read-only Hugging Face token for the gated OSWorld 2.0
tasks that `osworld-v2-tasks.yml` (costs $0) and the download step of a paid `osworld-v2` run use; both wait for
Approve), `~/.operon` and a local `.env`.

## Standing rules (Vickey)

### Who does what
- Be a senior engineering partner on Operon. Bring direction, improvements and computer-use research with the prep
  done, then brainstorm. Goal (2026-11-28): beat 44.4% FULL PASS on OSWorld 2.0.
- **Cloud project = planning only (Vickey, 2026-12-11: "I will use you for all research, planning, brainstorming,
  discussing work for Operon except Coding").** The claude.ai project does research, planning, specs, Jira,
  Confluence, health checks and summaries. It starts no coding thread, opens no code PR and runs no story pickup, fix-main
  or Dependabot thread. All coding runs in Claude Code in the cloud (claude.ai/code), not on her PC (Vickey, 2026-12-18); its to-do list is Jira (To Do, `tech-debt` or `spec-approved`, bugs first); the nightly tidy's `ready.md` is only a copy you can paste. Rule
  changes still go through a docs-only PR.
- Every code change follows the pipeline skill (`.claude/skills/pipeline/SKILL.md`): Claude plans, Haiku scans, Sonnet
  codes (Vickey, 2026-12-08; Codex is the reviewer, not the coder). Codex is the independent review for a low-risk or risky PR. A needs-vickey PR also gets a verifier of any model, and Fable. Never open a PR with failing tests.
- A story that fixes a failure found in a paid run adds a free check that fails without the fix (a scripted scenario in `evals/scenarios.py`, or for an executor fix the failing task's `evals/recordings/osw_*.json` with `expected_score`), named on the PR's "Free guard:" line (KAN-252); a PR that fixes no paid-run failure needs no such line ("n/a" is also fine).
- **Reviews are not verification**: every PR needs a real $0 end-to-end check with a run link before it is merged.
- **Fix every review note** (Codex, verifier, Fable), optional and cosmetic ones too, and get a clean re-review before
  merging. No follow-up stories for them. Reply on each finding: fixed and how, or not fixed and why.
- Codex reviews every PR, at most 3 rounds. A needs-vickey PR also gets a verifier of any model and one review by Fable, the top model
  available (today Fable 5.2). The order, re-reviews and when to park a PR are in `docs/CLAUDE.merging.md`.
- When main is broken, fix the real cause in a normal PR, never by skipping, disabling, ignoring or weakening a test
  or check; Codex, and on a needs-vickey PR the verifier and Fable, fail any PR that does. One try per break; a flaky result waits for the
  weekly summary, and she is told only if the try failed or stalled. No new story starts while a try is running. The
  pickup never starts a `paid-run` story on its own. The daily and weekly checks (KAN-222, KAN-223) run as scheduled tasks; their prompts live
  in the project. The story pickup (KAN-217) is retired (2026-12-11): stories are built in her cloud Claude Code sessions.
- Never drop or change a step of an approved plan without asking; if a run or step can't go as planned, stop and ask
  with options and a cost estimate.
- One story at a time; a story waiting only on her does not count. Bugs are filed in Jira with the `tech-debt`
  label, before new work.
- Dependabot PRs are handled without asking her; `needs-vickey` ones follow the needs-vickey rule below.
- Official benchmark graders only, no home-made judge. Experimental features ship behind an env flag, default off.

### Approvals
- Only work on Jira stories she approved: her own "Approved" comment, the `spec-approved` label, the `tech-debt` label, or the `pre-approved` label below. Story
  approval is never given by chat (a "merge" or a paid-run OK is a different thing and is given in chat). Claude never
  types "Approved" for her. Story discussion goes in Jira comments. A `tech-debt` or `spec-approved` label counts as her approval (Vickey, 2026-12-12, so her coding sessions stop asking
  per story); the label is added only under the rules in `tech-debt.md`. A PR that touches a needs-vickey file follows the next rule.
- A `needs-vickey` PR merges without her (Vickey, 2026-12-21); every check and review stays. The story thread merges it by hand under the conditions in
  `docs/CLAUDE.merging.md`, and right before that it must post a one-line comment on the PR that quotes Vickey's standing OK ("needs-vickey can be merged too without me", 2026-12-21) and links the verifier PASS, the Fable PASS and the green run for that head (KAN-336).
  Only a PR that weakens the paid-run Approve step or the no-paid-run rule, or raises a cost cap, still waits for her own "merge".
- "pause" stops all auto-work (an open `auto-work-paused` issue stops every merge); "resume" restarts it.
- Never close or resolve a thread without her OK, and confirm nothing was skipped.
- Before any permission prompt, tell her what it asks and why.
- `pre-approved` (KAN-220) is a narrow label for small, free bug, test or docs fixes. Read its rules in `docs/CLAUDE.planning.md` before adding it
  or working on a story that has it; when unsure, don't add it.

### Merging and PRs
- Every PR can merge itself, but no paid run without her explicit OK (2026-11-26). The gate merges ordinary PRs without a word from her (2026-12-18).
  Follow "Merging" in `CLAUDE.md` and the full rule in `docs/CLAUDE.merging.md` exactly. A "Real check:" run must cost $0.
- The benchmark VM runners are one-job runners, and `RUNNER_ADMIN_TOKEN` lives only in the `paid-runs` environment, never as a repo secret.
  Before starting a VM by hand, read `docs/CLAUDE.infrastructure.md`.
- Multiple PRs a day are fine. `main` is protected: PR required, required checks, no force push.
- Commit subjects: `Fix:`/`Feat:`/`Docs:`/`CI:`/`Chore:`/`Refactor:`/`Test:`, one line, with the Jira key when there is one.

### Planning and scope
- Plans and docs go in Confluence (space OPERON), not Claude Docs; add new pages to the OPERON home page table of
  contents (page 295140). Every doc starts with a document control header: dates, approver, status, doc version. One
  short "Spec:" page per weekly initiative; bugs get none.
- Jira: a few short plain paragraphs like KAN-202, no headings; plain titles (paid stories are recognised by the
  `paid-run` label, not a title prefix); every story under the one open epic, KAN-380. Start each Claude comment with "(from Claude)". No
  "deferred" stories: cancel with a comment, Done and label `cancelled`.
- Don't propose new in-house eval tasks or seasons without asking (see "Direction").

### Paid runs and budget
- No paid run (no `/bench` comment, no manual start of a paid workflow, no local run with a real model key, no PR
  whose own CI uses a model key) without her explicit OK for that run and its cost. An "ok" to something else or an
  earlier "merge" is not enough.
- Name the run by cell when asking: "Gemini · OSWorld · 25 tasks · once, about $X", with month-to-date spend against
  the $100/month cap. $10 default batch cap; at most one paid run (batch) per day; one benchmark at a time. Paid runs
  are public benchmarks only (KAN-184): OSWorld (`osworld-bench.yml`; one part of its full list, `osworld-full-bench.yml`, KAN-524), OSWorld 2.0 (`osworld-v2-bench.yml`), Online-Mind2Web (`mind2web.yml`, KAN-263; its official grader needs `OPENAI_API_KEY`, GPT-6 Luna), WebArena-Verified on the shop admin site (`webarena.yml`, KAN-496; its official checker needs no key), WebGames (`webgames.yml`, KAN-483; no grader), ScreenSpot grounding (`grounding.yml`) and Windows Agent Arena (`waa-bench.yml`).
  The one exception is our five-task sanity test (`sanity.yml`, `evals/sanity.py`; Vickey, 2026-12-24, KAN-526): it counts
  as that day's one paid run, needs her OK for the run and its cost and her Approve each time, and its results are never
  on the leaderboard or compared with OSWorld numbers.
- Agents never approve a waiting `paid-runs` run, never change that environment, never add a model key as a repo
  secret.
- Fixed days for paid runs from 2026-12-28 (Vickey, 2026-12-24: "fixing days for sanity testing and other paid runs and
  spreading it over the week"). Monday: the five-task sanity test with Gemini, Claude and GPT (`sanity.yml`, KAN-526).
  Wednesday: OSWorld, 25 tasks, one model, taking turns each week. Friday:
  Online-Mind2Web and WebArena-Verified in turn, 5 tasks (ScreenSpot grounding takes one Friday a month). Sunday:
  OSWorld 2.0, 1 task. No paid run on the other days. The days are only a calendar: nothing starts by itself, and each run
  still needs her OK for that run and its cost, and her Approve. If a model fails Monday's sanity test, skip its benchmarks
  that week until it is fixed; if nothing important changed in Operon since the last run, skip the day.
- Never add a scheduled starter for paid runs.
- $0 extra cost for CI and free automation: GitHub free runners only, no paid fallback (the benchmark VMs belong to an
  approved paid run). Free automation may break and be fixed forward; a paid run cannot be undone.
- Any local run that calls Gemini is a paid run. Keep tests on `GEMINI_API_KEY=fake-test-key`.
- Cloud: Google Cloud first. All infra through Terraform in a PR, no console clicks; she runs `terraform apply`.

### Working with Vickey
- **"Only bug me for paid runs" (Vickey, 2026-12-21).** This wins over the list in `docs/CLAUDE.planning.md`: right away, message her only
  about a paid run or something that could cost money. Everything else waits for the scheduled reports. Always answer her own messages.
- What may interrupt her between weekly summaries, the scheduled messages and their times, and how scheduled tasks and threads are named are in
  `docs/CLAUDE.planning.md`: the planning project follows them, and so does anyone who adds or renames a workflow, thread or scheduled task.
- Plain and short, everyday words: what happened, what it means, what she must do. Explain a problem first as a simple
  story. Name things fully ("the Operon CLI", not a bare command). Optimistic: upside first, caveats brief and last.
  Facts stay honest. Short, high-level replies; detail goes on the PR. Same in PRs, Jira and Confluence.
- Source or say so (KAN-334): every claim to her (chat, PR body, Jira comment, review verdict) names its source (a link,
  command output, a file path with line, or a test run) or says "not checked". No source, no claim.
- Visuals are a published web page, not an image; update the same link when the flow changes.
- Commands for her to run: one per message, one at a time, waiting for the result; each broken down part by part
  (flags, what it changes, whether it costs money, expected output); destructive steps after the step that could fail.
- When she critiques a draft, check what she means and propose wording first; don't edit until she agrees.
- Her PC has 8 GB RAM: no heavy jobs, no local Docker; the desktop e2e container test stays off it. Cloud sessions
  never touch or sync her local repo; she updates it herself with `git pull`. Smart App Control can block
  `.venv\Scripts\pip.exe` and `operon.exe` there: use `.venv\Scripts\python.exe -m pip` and `-m operon.cli`.

## Coding in Claude Code in the cloud (Vickey, 2026-12-18)
"All coding is happening in Claude Code Cloud not local." The steps are in `docs/local-playbook.md`; `docs/local-setup.md` is only for her own checkout
on the PC. Planning-project habits (project memory, `/mnt/project-files/`, the run-time log, the story pickup) do not apply in a coding session.

## Infrastructure

Jira is project **KAN** (one open epic, KAN-380), Confluence is space **OPERON**. The benchmark VMs, cloud accounts, PC verifier, eval dashboard,
Slack and PyPI are in `docs/CLAUDE.infrastructure.md`: read it before touching any of them. Workflows stop their VMs on their own; after manual work
check by hand that they are stopped.

| What | Where / how |
|---|---|
| Paid workflow | `benchmark.yml` "Run Operon on test tasks (paid)": manual dispatch (`cells`), `/bench grounding` or `/bench batch` PR comments. Paid runs are OSWorld, OSWorld 2.0, Online-Mind2Web, WebArena-Verified, WebGames, grounding and Windows Agent Arena only (KAN-184, KAN-263, KAN-483, KAN-496, KAN-497; WAA, OSWorld 2.0 and one part of OSWorld's full list run by hand through `waa-bench.yml`, `osworld-v2-bench.yml` and `osworld-full-bench.yml` on the OSWorld VM). Engines: `osworld-bench.yml`, `osworld-full-bench.yml`, `osworld-v2-bench.yml`, `waa-bench.yml`, `mind2web.yml`, `webarena.yml`, `webgames.yml`, `grounding.yml`. The one exception is the five-task sanity test, `sanity.yml`, on a free GitHub runner, started by hand (Vickey, 2026-12-24, KAN-526). Syntax in `evals/CLAUDE.md`. |
| Codex review | `codex-review-trigger.yml` posts `@codex review` on each non-draft pull request whose head is this repo, using the repo secret `CODEX_TRIGGER_TOKEN`. Not a required check. |

## Direction (not scheduled)
Later Operon is measured only on public benchmarks (OSWorld and similar) and we stop writing our own evals. Then fold
`osworld-bench.yml` into `benchmark.yml` as the main entry point; until she schedules that, OSWorld stays a separate
manual workflow.


