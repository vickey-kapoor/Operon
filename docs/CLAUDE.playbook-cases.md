# Playbook: special cases

Moved here word for word from `docs/local-playbook.md`, so it is read when needed instead of loading every session. The name starts with
`CLAUDE.` on purpose: the gate rates such files `risky`, as it does the other rules files.

## Gate gotchas (learned the hard way)
- Any new head commit, including "Update branch", resets CI, the Codex review, the verifier and the top-review marker for the new sha.
  One exception, on PRs the gate merges: a clean Codex review and its Real check carry over when the later commits leave the PR's own
  changes unchanged, such as a clean merge of main (KAN-338). Merge main in
  before the final reviews.
- A branch behind main is not ready: the sweep updates it and leaves a note. Branch rules need an up-to-date branch.
- If the sweep's own update is the head, its pull-request runs stop at `action_required` and GitHub can refuse the merge
  ("the base branch policy prohibits the merge") although every check is green (#573, gate run 50908546371). Merge main into
  the branch yourself before the sweep does; if the bot's update is already the head, your next real commit clears it.
- Right before merging a needs-vickey PR, re-check `gh api repos/vickey-kapoor/Operon/pulls/<n> --jq .mergeable_state`. Conflicts at the end of a Lessons list (the folder `CLAUDE.md` files) are common: keep both lines.
- A check can stay "in progress" with a success result (gitleaks did); re-run that free workflow.
- A `Real check:` link must be a successful run or job of the head sha. A commit link, an older run or a comment
  with no run link does not count (except with a carried review, above).
- While an open issue labelled `auto-work-paused` exists (`gh issue list --label auto-work-paused --state open`), the gate
  merges nothing and no agent merges by hand. Vickey writing "pause" starts it, "resume" ends it.

## Broken main
Fix the real cause in a normal PR. Never skip, disable, xfail, delete or weaken a test or check; no `continue-on-error`,
no longer time limit, no looser threshold, no new ignore or baseline entry (bandit baseline, mypy list, gitleaks
allowlist, ruff ignores, `# noqa`, `# type: ignore`, audit ignores, lower coverage floor). First start a fresh free run of
the failing workflow on main to check it is still red; never re-run the old run. A cancelled "Test (macOS, Python 3.14)" job
whose note says it "was not acquired by Runner" is GitHub being short of Macs, not a break. On a PR, re-run that job. One fix try per break. Give up when the
cause is outside the code or needs a paid run, and file a Jira story titled "Main broken: <check>". Add a Lessons line in the folder's `CLAUDE.md`.
Open a `main-broken` issue only if one is not open already.

## Dependabot
Handled without asking Vickey. Minor or patch bumps with green CI and no breaking notes that touch Operon go through the
normal pipeline (light is fine); a major bump or a breaking note is held and she is told in one line. Split bumps that must move together
(CodeQL `init` and `analyze`) become one PR of ours. Action bumps are one grouped PR a month and follow the needs-vickey steps (step 7). So do security bumps of the graders' requirement files in `evals/`.

## Hybrid agent work (KAN-268, spec Confluence 10485809)
Build order: KAN-269 rules, 270 core tools, then 271 browser, 272 Linux, 273 OSWorld VM, 274 channel counts, 275 Windows.
271 to 275 depend on 270's tool interface. KAN-276 is a paid OSWorld check: only with her own OK. Structure stays behind
the env flag that defaults to off (first invariant in `CLAUDE.md`). Wrap-up mode (2026-12-09) is lifted for hybrid work only.
