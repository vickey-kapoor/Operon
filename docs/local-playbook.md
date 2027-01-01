# Playbook: coding Operon with Claude Code in the cloud

Document control: created 2026-12-11 · approver: Vickey · status: draft for her merge · version 2 (2026-12-18: coding runs in the cloud, not on
the PC).

All coding happens in Claude Code in the cloud (claude.ai/code), not on Vickey's PC (Vickey, 2026-12-18). Stories are
built in the Operon coder project (Vickey, 2026-12-30); her own sessions take only what she hands them (2026-12-27). This playbook is not loaded by itself (that cost tokens in every
session and subagent): read it when you build a story. It adds what used to live only in the cloud project's memory and instructions. Rules in `CLAUDE.md`,
`docs/CLAUDE-CODE-REFERENCE.md` and the pipeline skill win if they differ. `docs/local-setup.md` is only for when she works in her own checkout on the PC.

## What does not apply in a coding session
- In her own sessions: `/mnt/project-files/`, project memory, the run-time log, the story pickup and its scheduled
  tasks. Do not recreate them in a coding session. PR attribution lines and assignees follow what the session itself
  is told.
- Never touch her checkout on the PC (she updates it herself with `git pull`), and do not start paid runs, ever,
  without her explicit OK for that run and cost.
- Run `git status` first and never overwrite uncommitted work. Never delete her old branches or stashes.

## How to stay light
- The cloud session is a Linux container: use `.venv/bin/python` where a command here shows `.venv\Scripts\python.exe`.
- Work in worktrees only when a coder subagent needs one.
- Run lint (`ruff`), `mypy` and the tests for the touched area in the session. For the full offline suite run it alone;
  if it runs out of memory or disk, run it one folder at a time (`tests/agent`, `tests/api`, ...), which covers the
  same tests. GitHub also does it for free: the PR's own `ci.yml` run covers every free job (Linux and Windows
  tests, lint, types, browser and desktop e2e), except on a docs-only PR (`tests/docs_only.sh`).
- Never run Docker (the desktop container test), the browser e2e suite, `live_server` tests or
  any benchmark in the session. CI runs them for $0. "Never open a PR with failing tests" refers to the tests run in the
  session.
- Any run that uses a real `GEMINI_API_KEY` is a paid run. Keep `GEMINI_API_KEY=fake-test-key` in every test command.
- On her PC only (8 GB RAM, so no heavy jobs there): Smart App Control can block `pip.exe` and `operon.exe`: use `.venv\Scripts\python.exe -m pip` and `-m operon.cli`.

## From story to merged PR (what each step needs)
**Who does which step:** Operon coder does steps 1 to 4, then fills in the PR description (step 5), leaves the PR a draft and hands it over with a handover note and the `ready-to-check` label, and a "Next:" line naming the next job (`docs/CLAUDE-CODE-REFERENCE.md`, "Keep building"); Operon reviewer marks it ready and does the rest, sending problems back to the coder, except wording in the PR description, which it corrects itself (`docs/CLAUDE-CODE-REFERENCE.md`, "Three claude.ai projects", which also has the exceptions).

1. **Story.** Claim it first: move it to In Progress and comment who is building it, with a link; never take one already In Progress. In Operon coder the queue decides which story is next, not the search below (`docs/CLAUDE-CODE-REFERENCE.md`, "Keep building"), but a queued job must pass the same approval checks: a `tech-debt` or `spec-approved` label with its "(from Claude)" comment, and no `decision` or `paid-run` label. Anywhere else, take the next story with this exact Jira search, and never one outside it (do not ask Vickey about an unlabelled story, even if it is first on the board: skip it, unless it is in an epic her yes covers, and then add `spec-approved` and the comment first; `docs/CLAUDE-CODE-REFERENCE.md`, "An epic yes covers all its stories"): `project = KAN AND status = "To Do" AND labels in (tech-debt, spec-approved) AND labels not in (decision, paid-run) ORDER BY Rank ASC`. Take the first result; a bug (wrong behaviour) before tests or cleanup. A label is the approval only with a "(from Claude)" comment saying where her yes is (the spec page, the epic, the small-spec rule, or the `tech-debt` rule): skip a story without one, and do not ask Vickey to approve a story that has both. The cloud project's nightly list `planning/ready.md` lives in its own files, not in this repo, so Vickey can paste it in; Jira is the source of truth. Work only on an approved Jira story (see "Jira" below). Check main is green first: the newest `ci.yml`
   and `security.yml` runs on main's head (`gh run list --workflow ci.yml --branch main --limit 3`). If main is red, fix
   main first (see "Broken main"). Check the bug is still real on main; if it is already fixed, comment on the story, mark it
   Done with label `cancelled`, and stop.
2. **Plan, scan, code.** Follow `.claude/skills/pipeline/SKILL.md`: Claude plans, `scanner` subagents (Haiku) look,
   `coder` subagents (Sonnet) write code in worktrees, and a one-file bug fix may use the light pipeline. Codex
   reviews; it does not code. The `lookalike` agent (Sonnet, read-only; not on a docs-only PR) lists other places that do the same kind of thing as the change; send each hit it says should be covered to a coder. The coder worktree has no `.venv`: use the main checkout's
   `.venv/bin/python` by absolute path with `PYTHONPATH=src`.
3. **Integrate.** Run lint, types and the tests, and run the `lookalike` agent (not on a docs-only PR). If the story fixes a failure found in a paid run, add its free check: a scripted scenario in `evals/scenarios.py` that fails without the fix (the default; required when the fix changes what the model sees or how the loop acts), or, for an executor fix, keeps the failing task's recording `evals/recordings/osw_*.json` with `expected_score` so the free OSWorld replay tracks it. Name it on a "Free guard:" line of the PR body (KAN-252); a PR that fixes no paid-run failure needs no such line ("n/a" is also fine). Run the red-test check (`.venv/bin/python scripts/red_test_check.py --base origin/main`):
   every changed test must fail on main's code. Put the lesson in the lesson file for the code it is about (listed in the root `CLAUDE.md`, "Lessons"; or a guard in `tests/test_invariants.py`) if the fix is for a mistake found in review or by a failed run. Put a gitleaks-looking test string such as `key="..."` in a variable before the first push, because the scan reads every commit.
4. **Real $0 check.** Run lint, types and the touched tests in the session, push, and open the PR as a draft straight
   away. The PR's own `ci.yml` run is the check: link that run (or one of its jobs, e.g. "Browser end to end (Chromium)"
   or "Desktop (Linux container)") on the "Real check:" line (on a docs-only PR those two jobs run nothing: `docs/real-check.md`). Do not also dispatch `ci.yml` on the branch: it repeats
   the same jobs. Dispatch on a branch only when there is no PR, or no PR run for the head. Each new commit gets its
   own PR run, and the "Real check:" link must be updated to it.
5. **Fill in the draft PR, then hand it over** once that run is green. The builder never marks it ready: Operon reviewer does, after its own check
   (`docs/merging.md`, "Who does it"; the gate skips drafts and Codex reviews only a ready PR). Fill
   `.github/pull_request_template.md`. The "Real check:" line goes at the top level, before
   any code block, and links a run of the head commit. Add a "Who did what" line (for example
   `Who did what: Plan: Claude (Opus) · Scan: Haiku x2 · Code: Sonnet x1`), with results and never a placeholder
   such as "pending", "in progress", "running", "TBD", "WIP" or "queued" (the gate also refuses "todo", "waiting",
   "not started", "not yet" and the like as a whole status, and "running" anywhere on the line, even in "tests running
   green"). Keep it current after every stage. Commit subjects: `Fix:`, `Feat:`, `Docs:`, `CI:`, `Chore:`,
   `Refactor:`, `Test:`, one line, with the Jira key when there is one. A PR that fixes a bug an earlier merged PR caused
   has a `Caused by: #n` line (KAN-656).
   A PR that changes `src/` also needs the hidden tests to pass on its head first. Operon reviewer runs them; whoever builds the change never opens their repo (`docs/merging.md`, "Hidden tests before ready").
6. **Codex.** `codex-review-trigger.yml` asks for a review when the PR is ready. Request another with a comment
   `@codex review` after each new head. Reply on every finding (fixed and how, or not fixed and why), optional and
   cosmetic ones too. At most 3 rounds, then park the PR (`docs/merging.md`). The Codex review after a Fable fix commit does not count.
7. **Needs-vickey PRs only** (workflows except the four non-paid ones, paid-run machinery, merge check, the code owners file, `infra/`,
   model and cost settings, every `.claude/` file): only if the PR touches paid runs, costs or the merge check (`docs/merging.md`, "When the verifier and Fable run"; otherwise Codex is the only review), run the `verifier` subagent, then the `reviewer` subagent (Fable 5.2)
   once on the final commit. Post the verdict verbatim in its own comment with
   `<!-- operon-top-review: PASS <full head sha> -->`. The auto-merge gate trusts Codex's clean review of the head, not that comment and not the operon-verifier app's check runs (`docs/verifier-app.md`). The story thread does not post those checks; only the PC verifier, a separate Windows account on Vickey's PC, holds the app key (KAN-379). The build session fixes every note, on a draft again (wording in the PR description: the reviewer corrects it, `docs/merging.md`, "Who does it"); then re-verify, ask Codex again and run one more review
   on the new head (Codex only when Fable passed and the fix is wording-only: `docs/merging.md`, "A wording-only fix after Fable passed"); if problems remain, park the PR. Once all of it passes on the head, merge it yourself, without
   asking Vickey (2026-12-21: "needs-vickey can be merged too without me"), under the hand-merge conditions in `docs/merging.md`. Right before that,
   post a one-line comment on the PR that quotes Vickey's standing OK ("needs-vickey can be merged too without me", 2026-12-21) and links the verifier PASS, the Fable PASS and the green run for that head (KAN-336; the two PASS links only where those reviews run). A PR that weakens the paid-run Approve step or the no-paid-run rule, or raises a cost cap, still waits for her "merge".
8. **Merge.** The gate merges `low-risk` and `risky` PRs by itself. Do not enable GitHub auto-merge and do not merge by
   hand, except as `docs/merging.md` allows. When everything is green and answered, start the gate yourself because its
   schedule fires late: `gh workflow run pr-gate.yml --ref main`. It is the gate, not a paid run.
9. **After the merge.** Move the Jira story to Done with a "(from Claude)" summary comment: this is a fixed last step, it keeps the Sunday summary right. Tell Vickey only if she
   must act. A session that made no commit (such as the check-and-ship one) leaves its session link in a PR comment, so
   the job record counts it (KAN-656).

## Save what your session cost (KAN-661)
Every session that worked on the job (build, fix, check) saves its own cost estimate before it stops, on any turn after
its first; a build session does it when CI wakes it after the handover. How: `docs/benchmarks-reference.md`, "Saving a
session's cost (KAN-661)". If the database says there is no table yet, the workflow has not run since the merge: skip it.
No amount goes in a PR, Jira or a log.

## Do not pile up PRs
At most 3 of your PRs wait on Vickey (a decision, or a paid-run PR's "merge") at once. At the cap, finish or unblock those before starting
another story, and say so.

## Gate gotchas (learned the hard way)
- Any new head commit, including "Update branch", resets CI, the Codex review, the verifier and the top-review marker for the new sha.
  One exception, on PRs the gate merges: a clean Codex review and its Real check carry over when the later commits leave the PR's own
  changes unchanged, such as a clean merge of main (KAN-338). On a needs-vickey PR, a wording-only fix keeps the verifier's and Fable's PASS (`docs/merging.md`, "A wording-only fix after Fable passed").
- A branch may be behind main when it merges: Vickey turned off "Require branches to be up to date before merging" on
  2026-12-30 (KAN-655). Merge main into a branch only when the two clash (`mergeable_state` is `dirty`), when the PR needs
  something that is only on main, or when main was broken and the fix is there. Being behind alone is no reason: each merge
  of main runs every check again.
- The risk that leaves: two PRs that each pass alone can break main together. `ci.yml` runs on main after each merge and every
  night; if it goes red, see "Broken main".
- If GitHub still says `mergeable_state` behind (it did while that setting was on), the sweep updates the branch. That bot update's own
  pull-request runs stop at `action_required`, and GitHub can refuse the merge although every check is green (#573, #798);
  your next real commit clears it.
- Right before merging a needs-vickey PR, re-check `gh api repos/vickey-kapoor/Operon/pulls/<n> --jq .mergeable_state`. Conflicts at the end of a Lessons list (`docs/lessons/`) are common: keep both lines.
- A check can stay "in progress" with a success result (gitleaks did); re-run that free workflow.
- A `Real check:` link must be a successful run or job of the head sha. A commit link, an older run or a comment
  with no run link does not count (except with a carried review, above).
- While an open issue labelled `auto-work-paused` exists (`gh issue list --label auto-work-paused --state open`), the gate
  merges nothing and no agent merges by hand. Vickey writing "pause" starts it, "resume" ends it.

## Broken main
The fix or undo PR follows the split too: its builder opens it as a draft and Operon reviewer checks it, before any other PR.
The one owner named by the project chat fixes the real cause in a normal PR, or undoes the whole merge that broke main in one
(Vickey, 2026-12-30); anyone else only reports it. Never skip, disable, xfail, delete or weaken a test or check; no `continue-on-error`,
no longer time limit, no looser threshold, no new ignore or baseline entry (bandit baseline, mypy list, gitleaks
allowlist, ruff ignores, `# noqa`, `# type: ignore`, audit ignores, lower coverage floor). First start a fresh free run of
the failing workflow on main to check it is still red; never re-run the old run. One try per break, a fix or an undo; the 6 PM
review says how it went. Give up when the
cause is outside the code or needs a paid run, and file a Jira story titled "Main broken: <check>". Add a line to the lesson file for that code.
Open a `main-broken` issue only if one is not open already.

## Dependabot
Operon reviewer checks these. Dependabot opens them ready and they may stay ready: no session of ours wrote them, and the gate cannot merge one
until its description has a "Real check:" line, which the reviewer adds after its own check. If one needs a change of ours, the reviewer turns it to a draft and Operon coder makes the change.
Handled without asking Vickey. Minor or patch bumps with green CI and no breaking notes that touch Operon go through the
normal pipeline (light is fine); a major bump or a breaking note is held and she is told in one line. Split bumps that must move together
(CodeQL `init` and `analyze`) become one PR of ours. Action bumps are one grouped PR a month and follow the needs-vickey steps (step 7). So do security bumps of the graders' requirement files in `evals/`.

## Jira rules for code work (project KAN, plain words)
- Only approved stories: label `tech-debt` (small free bug fixes), label `spec-approved` (her yes is on its epic or
  spec, or the comment names the small-spec rule: `docs/CLAUDE-CODE-REFERENCE.md`, "A small spec starts without waiting"), or her own plain "Approved" comment on older stories. A chat message is never an approval (her reply to a 6 PM
  review that numbers the spec is, once recorded: `docs/CLAUDE-CODE-REFERENCE.md`, "Planning and scope"), and never type "Approved" for her.
  Any other comment from her on a story stops it. Skip `decision`, `paid-run` and blocked stories. Bugs come before new work.
- Every comment starts with "(from Claude)". The Atlassian connector posts as her account, so a comment that does not start
  that way would read as her approval. Waiting on her is In Review, started is In Progress.
- Story text, like KAN-555, in short plain words: What, Why, Today, Files likely touched, Check for $0, Paid step. No $0
  check, not ready to build. Plain title, no `Fix:` prefix. A spec's stories sit under its own epic, which links the spec;
  her approval of the spec or the epic covers them all, ones added later too, with no approval per story; bugs under KAN-585 "Bug fixes", other work under KAN-380
  "Operon open work".
- A new bug found while coding becomes a `tech-debt` story without asking (only if small, free, no model call and not a
  gated file; else label `inbox`). A feature idea is not a story: tell Vickey in the summary.
- Cancelled work: comment, move to Done, add label `cancelled`. No "deferred" stories.
- The Atlassian connector cannot move new stories onto the board. Say so; the cloud project does that.

## Writing
Plain, short, everyday words. Say what happened, what it means, what she must do. Upside first, caveats last. Name things
fully ("the Operon CLI"). Commands she must run: one per message, each part explained, with cost and expected output.
When she critiques a draft, propose wording first and edit only after she agrees. Detail goes on the PR, not in chat.
Every claim names its source (a link, command output, `file:line`, or a test run) or says "not checked" (KAN-334).
