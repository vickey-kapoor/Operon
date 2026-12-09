---
name: pipeline
description: Operon's coding pipeline for any code change - Claude plans, Haiku scanners find, Codex codes in isolated worktrees (driven by Claude). Codex reviews an ordinary PR. A needs-vickey PR also gets a verifier of any model and a Fable review. Use for every story and every code change, small ones included.
---

# Pipeline: Claude plans, Haiku scans, Codex codes

Use this for every code change in Operon, small ones too. The main session (Opus) plans, hands out the work and
integrates. It does not write the code itself, except under the light pipeline below.

## Light pipeline (tiny fixes)
- A bug fix that changes one file (plus its test) may skip steps 2 and 3: the main session finds the code and writes
  the fix and its test itself (Vickey, 2026-11-30, to cut token use). A Lessons line in `CLAUDE.md` for that fix does
  not count as a second file.
- Step 3's test rule still applies: the test must fail without the fix (or the `no-red-test` label rules apply).
- Steps 1, 4 and 5 still apply: the real $0 check always runs. Codex is the independent review for a low-risk or
  risky PR (Vickey, 2026-12-08). Step 6, a verifier of any model, and a Fable review are for a needs-vickey PR only.
- Anything bigger uses the full pipeline. Name the light pipeline in the "Who did what" line, for example
  `Plan+Code: Claude (Opus, light pipeline)`. A needs-vickey PR adds `· Verify: any model · Review: Fable 5.2`.

## 1. Plan (main session, Opus)
- Read the story and the code it touches. Write a short step-by-step plan: what to change, where, and the exact
  search patterns the scanners should use.
- Post the plan in the thread and carry on. Stop for Vickey only where "Merging" in `CLAUDE.md` says she decides (paid
  runs, `needs-vickey` merges: every workflow and action file, except an edit to the five non-paid workflows (ci.yml,
  security.yml, red-test.yml, fork-pr-guard.yml, dashboard-data.yml), which is risky; paid-run and merge-check changes, the Terraform in
  `infra/`, see the list in `CLAUDE.md`).

## 2. Scan (Haiku)
- Start `scanner` subagents (`.claude/agents/scanner.md`, Haiku) in parallel, one per area of the plan.
- Use a Sonnet helper instead only when the search needs reasoning across files.
- Check the scan covered every area in the plan before moving on.

## 3. Code (Codex, driven by Claude)
- Since 2026-12-06 (Vickey) Claude does the planning and Codex does the coding (except under the light pipeline
  above). Run Codex once per fix, each in its own git worktree and driven by Claude. Fixes that touch the same
  file share one run. Give each Codex run the rules in `.claude/agents/coder.md` (no paid runs or `live_server`
  tests, no real model key, no push, the main venv with `PYTHONPATH=src` and the fake key, report the proof lines;
  follow its invariants rule).
- The `coder` subagent (`.claude/agents/coder.md`, Sonnet) is the fallback only, for when Codex is unavailable. Say
  so in "Who did what" when it is used.
- Coder worktrees branch from `main`. For work on an unmerged branch, tell the coder to check that branch out first.
- Every fix ships with a test that fails without it.
  CI checks this (`Tests fail without the fix`, KAN-280); a PR that changes Python code under `src/` (`src/**/*.py`) with no changed test fails; prompt, yaml and other data-only `src/` changes are skipped. Label `no-red-test` only for a refactor that keeps behaviour the same, or when the changed tests pass on base by design (e.g. a new guard in `tests/test_invariants.py`), and say why in the PR body; the verifier checks that reason. Then re-run the failed job, since the check reads labels when it runs.
- If a coder fails its tests twice, or the fix needs a design decision across modules, hand it to an Opus helper
  subagent (not the main session) and say so on the checklist.

## 4. Integrate (main session)
- Merge the coders' commits onto the story branch. Run lint, type check and the tests (commands in `CLAUDE.md`) on the
  combined result. The main session does not fix code itself: it sends any breakage back to a coder. It may only
  resolve merge conflicts. Under the light pipeline there is no coder, so the main session fixes it itself. Never open a
  PR with failing tests.

## 5. Real $0 check (main session)
- Run the change for real at $0: a real end-to-end test run, a dry run on GitHub, or a replay of real data. Never a paid run, never a real model key.
- Put a "Real check:" line in the PR body with the run or log link and what it showed. Tests and reviews alone do not count.
- The gate refuses to merge without that line and leaves a note (KAN-298). It does not require an operon-verifier marker (Vickey, 2026-12-08).

## 6. Verify (needs-vickey only)
- A low-risk or risky PR has no verifier step. Codex's clean review of the head is its independent review (Vickey, 2026-12-08).
- For a needs-vickey PR, start a fresh verifier (any model, `.claude/agents/verifier.md`) that did not write the change. It checks every
  finding and every fix, checks the "Real check:" line and that its link shows what the line claims, and reruns lint, types and tests. Send what it finds back to a coder (light pipeline: the main session fixes it
  itself), then verify again on the new head. The gate does not read this result: Vickey decides.
- Codex review: at most 3 rounds. If problems remain after round 3, ask Vickey. The Codex review after a Fable
  fix commit (below) does not count toward the 3.
- Fable reviews only needs-vickey PRs (Vickey, 2026-12-06), with the verifier above. A plain risky PR merges on Codex. A needs-vickey PR
  still waits for Vickey's own merge.
- Run Fable once, at the end, on the final commit (after Codex and the verifier), not after every fix. Fix every note
  it makes, optional ones too. If that needs a new commit, run the verifier, one more Codex review (comment `@codex review`; the PR gate needs a Codex review on the head
  commit) and one more Fable pass on the new head. That is the only extra round: if the second Fable pass or that Codex
  review still finds problems, ask Vickey instead of starting another round.
- See "Merging" in `CLAUDE.md` for the markers, the no-paid-run rule and the rule that agents never merge by hand, except as Merging allows.

## Record who did what
- Show each stage on the progress checklist with the model that ran it.
- Add one line to the PR body, for example:
  `Who did what: Plan: Claude (Opus) · Scan: Haiku x2 · Code: Codex x1`. A needs-vickey PR adds `· Verify: any model · Review: Fable 5.2`.
- If a stage was handed to a different model, name it and say why.
- Update the line in the PR body each time a stage passes, and, for a needs-vickey PR, before posting the verifier note and the top-review marker.
- Write the result (for example "Review: Fable 5.2 (PASS on <short sha>)"), never a placeholder such as "pending" or "in progress".
- The PR gate refuses a "Who did what" line that still says "pending" or "in progress" (KAN-300).
