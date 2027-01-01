---
name: pipeline
description: Operon's coding pipeline for any code change - Claude plans, Haiku scanners find, Sonnet coders write the code in isolated worktrees. Codex reviews an ordinary PR. A needs-vickey PR that touches paid runs, costs or the merge check also gets a verifier and a Fable review. Use for every story and every code change, small ones included.
---

# Pipeline: Claude plans, Haiku scans, Sonnet codes

Use this for every code change in Operon, small ones too. The main session (Opus) plans, hands out the work and
integrates. It does not write the code itself, except under the light pipeline below.

## Coding sessions (Claude Code in the cloud, Vickey, 2026-12-18)
- Coding runs in Claude Code in the cloud (claude.ai/code), not on her PC. Read `docs/local-playbook.md` first: session limits, the Real check
  from the draft PR's own `ci.yml` run (no extra dispatch), gate gotchas, Jira rules.
- Step 6's Fable review uses the `reviewer` agent (`.claude/agents/reviewer.md`). The planning project's memory
  and run-time log do not apply; PR attribution lines follow what the session itself is told.

## Two sessions per job: one builds, a fresh one checks (KAN-658)
The agent that wrote a change never passes it. This holds for every job, a small fix under the light pipeline too.
The only exceptions are the builds the planning project ships itself (`docs/CLAUDE-CODE-REFERENCE.md`, "Three claude.ai projects").
- **The build session (Operon coder)** does steps 1 to 5, opens the PR as a draft, and stops there. It never marks a PR ready, not even
  its own docs fix: the gate merges a ready PR without knowing if anyone checked it. If a PR was opened ready by mistake, turn it back to a draft at once.
- **Handover note**: a short PR comment, a new one for every handover, with the story, the head commit, what changed, what was not checked, where to look
  hardest, and a "Lesson:" line: the file its lesson line is in, or why it needs none. A docs change needs a note too. Then put the label
  `ready-to-check` on the PR: that is how Operon reviewer finds it (`docs/CLAUDE-CODE-REFERENCE.md`, "The label hands the work over").
- **The check session (Operon reviewer)** is a new session that did not build the job. It checks the draft against the story, then does
  step 6 and the merge, as `docs/merging.md` says ("Who does it"). A PR that was sent back gets a new check session when it returns.
- **Problems found** go back to the build session, on the same PR. What the check session finds itself goes in one list in round 1. The check session never pushes a fix. Only wording in the PR description does not go back: the check session corrects that itself (`docs/merging.md`, "Who does it"). The PR is turned back to a draft before the fix is pushed, or
  the gate may merge the fix unseen. The builder looks at that before each push, and turns the PR to a draft itself if it is still ready.
- **A big or unclear job gets its own planning session first**: it needs more than one PR, or the story leaves a design choice
  open. Operon planning and research decides that, and runs the session before it sends the job to Operon coder. That session writes no code. It puts
  the plan in a Jira comment on the story and stops; the build session starts from it. A build session that finds the job is bigger than it
  looked (more than one PR, or much more than the story says) stops, and it goes back to planning; for one that is only unclear it takes the safest reading (`docs/CLAUDE-CODE-REFERENCE.md`, "Three claude.ai projects").

## Light pipeline (tiny fixes)
- A bug fix that changes one file (plus its test) may skip steps 2 and 3: the main session finds the code and writes
  the fix and its test itself (Vickey, 2026-11-30, to cut token use). A line in a lesson file for that fix does
  not count as a second file.
- Step 3's test rule still applies: the test must fail without the fix (or the `no-red-test` label rules apply).
- Steps 1, 4 and 5 still apply: the real $0 check always runs. Codex is the independent review for a low-risk or
  risky PR (Vickey, 2026-12-08). Step 6, a verifier of any model and a Fable review, is only for a needs-vickey PR that touches paid runs, costs or the merge check.
- Anything bigger uses the full pipeline. Name the light pipeline in the "Who did what" line, for example
  `Plan+Code: Claude (Opus, light pipeline)`. A PR that got step 6 adds `· Verify: any model · Review: Fable 5.2`.

## 1. Plan (main session, Opus)
- Read the story and the code it touches. Write a short step-by-step plan: what to change, where, and the exact
  search patterns the scanners should use.
- If the story fixes a failure found in a paid run, plan its free check too. A story that fixes a failure found in a paid run adds a free check: a scripted scenario in `evals/scenarios.py` that fails without the fix (the default; required when the fix changes what the model sees or how the loop acts), or, for an executor fix, keeps the failing task's recording `evals/recordings/osw_*.json` with `expected_score` so the free OSWorld replay tracks it. The PR body names it on a "Free guard:" line (KAN-252); a PR that fixes no paid-run failure needs no such line ("n/a" is also fine).
- Post the plan in the thread and carry on. Stop for Vickey only where `docs/merging.md` says she decides: paid
  runs, and the "merge" of a PR that weakens the paid-run Approve step or the no-paid-run rule, or raises a cost cap.
  Other `needs-vickey` PRs do not stop for her. `needs-vickey` PRs are merged by hand, and step 6 applies to some of them. They are: every workflow
  and action file, except an edit to the four non-paid workflows (ci.yml, security.yml, red-test.yml,
  dashboard-data.yml), which is risky; paid-run and merge-check changes, the Terraform in `infra/`, the code owners
  file and every `.claude/` file (see the list in `docs/merging.md`).

## 2. Scan (Haiku)
- Start `scanner` subagents (`.claude/agents/scanner.md`, Haiku) in parallel, one per area of the plan.
- Use a Sonnet helper instead only when the search needs reasoning across files.
- Check the scan covered every area in the plan before moving on.

## 3. Code (Sonnet)
- Start one `coder` subagent (`.claude/agents/coder.md`, Sonnet) per fix, each in its own git worktree. Fixes that
  touch the same file share one coder. Codex is the reviewer, not the coder.
- Coder worktrees branch from `main`. For work on an unmerged branch, tell the coder to check that branch out first.
- Every fix ships with a test that fails without it.
  CI checks this (`Tests fail without the fix`, KAN-280); a PR that changes Python code under `src/` (`src/**/*.py`) with no changed test fails; prompt, yaml and other data-only `src/` changes are skipped. Label `no-red-test` only for a refactor that keeps behaviour the same, or when the changed tests pass on base by design (e.g. a new guard in `tests/test_invariants.py`), and say why in the PR body; the verifier checks that reason. Then re-run the failed job, since the check reads labels when it runs.
- If a coder fails its tests twice, or the fix needs a design decision across modules, hand it to an Opus helper
  subagent (not the main session) and say so on the checklist.

## 4. Integrate (main session)
- Merge the coders' commits onto the story branch. Run lint, type check and the tests (commands in `CLAUDE.md`) on the
  combined result. The main session does not fix code itself: it sends any breakage back to a coder. It may only
  resolve merge conflicts. Under the light pipeline there is no coder, so the main session fixes it itself. Never open a
  PR with failing tests (the tests run in the session; open the draft right after the push). For a story that fixes a failure found in a paid run, check the PR body has its "Free guard:" line and that the named
  scenario fails without the fix (or that the kept `osw_*` recording has `expected_score`); see the rule in step 1.

## 4b. Look-alike check (every PR that is not docs-only)
- After integration and before handing the PR over, run the `lookalike` agent (`.claude/agents/lookalike.md`, Sonnet, read-only) on every PR except a docs-only one (only Markdown files changed; write `Look-alike: skipped, docs only`; Vickey, 2026-12-26), whatever its label (low-risk, risky or needs-vickey; step 6 is separate), giving it the base and head. Under the light pipeline too: there the main session runs it and fixes a hit itself only while the PR stays one file plus its test; a hit that needs another file moves the work to the full pipeline (a coder fixes it), or becomes its own story if it is outside this change. It finds other places in the repo that do the same kind of thing as the change (KAN-242).
- In the full pipeline the main session sends each "should be covered" hit back to a coder like a verifier finding, and checks those places in the new diff itself. It runs the agent again only when the fix changed what the PR protects. "Unsure" hits get a look from the main session; say in the PR what was decided.
- Record the result in "Who did what", for example `Look-alike: 3 hits, 2 fixed`, or `Look-alike: none found`.

## 5. Real $0 check (main session)
- Run the change for real at $0: a real end-to-end test run, a dry run on GitHub, or a replay of real data. Never a paid run, never a real model key.
- Put a "Real check:" line in the PR body with the run or log link and what it showed. Tests and reviews alone do not count.
- Every claim in the PR body (Proof, Real check, results) names its source (link, command output, `file:line`, test run) or says "not checked" (KAN-334).
- The gate refuses to merge without that line and leaves a note (KAN-298). An ordinary PR merges on green required checks and a clean Codex review. The operon-verifier app's check runs are not required. A comment does not count as that review (docs/verifier-app.md).

## 6. Verify (needs-vickey only; the check session, never the one that built it)
- The verifier and Fable run only on a needs-vickey PR that touches paid runs, costs or the merge check (Vickey, 2026-12-26; `docs/merging.md`, "When the verifier and Fable run"); any other needs-vickey PR gets Codex only. The steps below that name either one apply only then.
- Verifier and Fable are for those PRs: that is the review in the check session. A low-risk or risky PR has no verifier step there. Codex's clean review of the head is its independent review (Vickey, 2026-12-08). The auto-merge gate trusts Codex's clean review of the head, not a comment and not the PC verifier's app checks (docs/verifier-app.md).
- For a needs-vickey PR, start a fresh verifier (any model, `.claude/agents/verifier.md`) that did not write the change. It checks every
  finding and every fix, checks the "Real check:" line and that its link shows what the line claims, and reruns lint, types and tests. Turn the PR back to a draft and send what it finds to the build session, which
  gets it fixed (light pipeline too; the check session never writes a fix, it only corrects wording in the PR description), then verify again on the new head. The gate does not read this result: it never merges these, and Operon reviewer merges them by hand (`docs/merging.md`).
- Codex review: at most 3 rounds. If problems remain after round 3, park the PR (see below). The Codex review after a Fable
  fix commit (below) does not count toward the 3.
- Fable reviews only needs-vickey PRs (Vickey, 2026-12-06) that the first bullet of this step covers, with the verifier above. A plain risky PR merges on Codex's clean review of the head. Operon reviewer merges a needs-vickey PR
  by hand, under the conditions in `docs/merging.md`. Only a PR that weakens the paid-run Approve step or the no-paid-run rule, or raises a cost cap, still waits for Vickey's own "merge". Right before the hand merge,
  post a one-line comment on the PR that quotes Vickey's standing OK ("needs-vickey can be merged too without me", 2026-12-21) and links the verifier PASS, the Fable PASS and the green run for that head (KAN-336; the two PASS links only where those reviews run).
- Run Fable once, at the end, on the final commit (after Codex and the verifier), not after every fix. The build session fixes every note
  it makes, optional ones too, on a draft again (the check session corrects wording in the PR description itself). If Fable passed and the fix only changes wording, a clean Codex review of the new head is enough: no new verifier or Fable run (Vickey, 2026-12-26; what counts is in `docs/merging.md`, "A wording-only fix after Fable passed"). If it needs any other new commit, run the verifier, one more Codex review (comment `@codex review`; the PR gate needs a Codex review on the head
  commit) and one more Fable pass on the new head. That is the only extra round: if the second Fable pass or that Codex
  review still finds problems, park the PR instead of starting another round.
- To park a PR: post one comment listing what is left, turn the PR back to a draft and leave the story In Review
  (`docs/merging.md`).
- See `docs/merging.md` for the markers, the no-paid-run rule and the rule that agents never merge by hand, except as Merging allows.

## Record who did what
- Show each stage on the progress checklist with the model that ran it.
- Add one line to the PR body, for example:
  `Who did what: Plan: Claude (Opus) · Scan: Haiku x2 · Code: Sonnet x1`. Add `· Look-alike: N hits, M fixed`. A PR that got step 6 adds `· Review: Fable 5.2`, and `· Verify: any model` when the verifier ran.
- If a stage was handed to a different model, name it and say why.
- Live lights: in a project thread that has the artifact database tool `db_write`, report each helper to the page "Operon agents at work" (find its slug with `list_artifacts`, or in project memory `role-agents.md`). Report (lights and feed) only while the page is private to Vickey (check once per session that `get_artifact` shows `read` as `owner`); otherwise skip. Before starting one, `set` `runs/<first name, lowercase>-<KAN key>-<UTC HHMMSS at start>-<n>` (n = 1, 2, ..., a different number for each helper running at once) to `{agent: "<First name>", working: true, job: "<KAN key>", at: "<UTC ISO time now>"}`. When it returns, `delete` that helper's own document with `ifVersion` from your last write. The page ignores a light older than 45 minutes, so a stopped thread's light goes out by itself. If a write is refused, read the document and retry once. No tool, or a failed write: carry on, it never blocks work. Send nothing but the name, story key, time and the feed text below.
- Feed: with the same tool, add one line when a helper starts, when it returns (what it found or did), and at each main step of the story (PR opened, CI result, review result, merged): `set` `feed/<UTC YYYYMMDD-HHMMSS>-<name>-<n>` to `{agent, job, text, at}`. `agent` is "Max" for the thread's own steps. `text` is under 100 characters of plain words: no code, file contents, logs, secrets, personal details or unfixed security problems. Never write a step that did not happen. No tool, or a failed write: carry on, it never blocks work.
- Update the line in the PR body each time a stage passes, and, for a needs-vickey PR, before posting the verifier note and the top-review marker.
- Write the result (for example "Review: Fable 5.2 (PASS on <short sha>)"), never a placeholder such as "pending" or "in progress".
- The PR gate refuses a "Who did what" line or section that still holds a placeholder: "pending", "in progress", "running", "TBD", "WIP" or "queued" anywhere, and "todo", "waiting", "not started", "not yet" and the like as a whole status (KAN-300, KAN-309; the list is `PLACEHOLDER_WORDS` and `WHOLE_STATUS_PLACEHOLDERS` in `scripts/pr_gate.py`).
