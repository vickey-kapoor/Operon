# Handoff: work done in Claude Duet (Dec 11, 2026)

For a local Claude session picking up Vickey's Operon work. Repo: github.com/vickey-kapoor/Operon. Jira/Confluence site: vickeykapoor11.atlassian.net (project KAN).
Everything below is a summary of notes and thread reports; check the repo, GitHub and Jira for the live state before acting.

## 1. OSWorld run for Operon's hybrid mode (OPEN, waiting on Vickey)

**Goal:** measure hybrid perception (structure + shell/files tools) against vision-only on OSWorld-Verified (Jira KAN-276; KAN-273 = hybrid on the OSWorld VM).

**Done**
- PR #464 (OSWorld structure + tools: `osworld_structure.py`, `osworld_tools.py`) finished and merged by the merge gate on Dec 11 at head 61ff9e1, after several Codex rounds (fixes: click landing on a window in front, typing pressing a button, inactive window controls listed under active window, editable AT-SPI `text` role, long typing outlasting the 20 s ACT_TIMEOUT_S).
- PR #471 (runner/workflow switch for hybrid) merged by squash on Vickey's word at head fd72625 -> main 5f39139 (Dec 12 ~01:25 UTC).
  - Hybrid sets `OPERON_ALLOWED_FILE_ROOTS=/home,/tmp,~`; vision-only sets it to "". Workflow refuses hybrid+model and a missing KAN-273 file before "Start the VM".
  - Known limit: file-guard stops show as `stop_reason=waiting_for_user`, same as other waits.

**Plan Vickey picked:** 3 paired runs, one batch a day. Each batch = two cells on `benchmark.yml`: `osworld cap=8; osworld hybrid cap=8`, `max_total_usd 16`. Note: `cap=8` is USD per cell; each cell runs all 25 tasks (an earlier "8 tasks each" was wrong). Model: Gemini 3.5 Flash, same commit and day for both arms. Log per-task flips, how often each way of acting was used (code / structure / pixels), and false-done count.

**Current state**
- Run 1 dispatched Dec 12 ~01:26 UTC on main 5f39139: GitHub Actions run **48912769611**, waiting on Vickey's **Approve** in the `paid-runs` environment. Never approve it for him.
- Runs 2 and 3 still to do (one a day, each needs his OK on the $16 cap and his Approve). Then report the comparison.

**Baselines / context**
- Gemini vision-only 21/25, $3.11, Nov 15 (run 43772106772, main 2b48319, old Azure VM). Not a fair same-code baseline: many OSWorld fixes since, new GCP VM. Claude 20/25 $1.28 Nov 25.
- Spec success bar: Gemini >= 23/25 with hybrid, no higher cost per task.
- Rules: $100/month cap, one paid run a day, every paid run needs his GitHub Approve.

## 2. Stop agents merging PRs that need Vickey (OPEN, waiting on Vickey)
- Review (done): PRs #436 (merge check hardening, merged by Cursor bot Dec 6) and #457 (deleted fork-pr-guard.yml, Dec 9) merged without his sign-off; also unproven #454, #460, #434. Agents act as his GitHub account, so hand merges look like his. Gate never merges `needs-vickey`; only CLAUDE.md forbids hand merges.
- Story created: **KAN-343** under KAN-210 ("Agent-verified PRs"), To Do, assigned to him. Recommended fix: code owner review ruleset + narrowed CODEOWNERS (today `* @vickey-kapoor`), with a separate agent account as a prerequisite; post-merge audit as a stopgap. Unverified: whether a ruleset saves code owner review with 0 required approvals.
- Next: Vickey marks KAN-343 Approved in Jira, then agents build the CODEOWNERS PR and he changes the GitHub settings.

## 3. LinkedIn post on hybrid perception (READY, for Tue Dec 15)
Vickey chose the first draft (with lists). Graphics: `docs/handoff/2026-12-11/linkedin-2026-12-15-hybrid/g1-three-ways.png` (one agent, three ways to act) and `docs/handoff/2026-12-11/linkedin-2026-12-15-hybrid/g2-before-switch-on.png` (measure first: 21/25 vs "? / 25 not measured yet"); SVG sources alongside. Lead with g1 if using only one. Standing preference: every LinkedIn post draft comes with a couple of graphics.

Draft:

> Operon was built on one rule: the agent sees the screen as pixels and acts by clicking. Nothing else.
>
> Last week I retired that rule.
>
> When I went through my recent OSWorld misses, 3 of 9 came from the agent not knowing how an app works. A settings file, a shell command or a named button would have solved them directly. Squinting at a screenshot didn't.
>
> So Operon now has three ways to act, and the model picks one at each step:
> - Code: shell and files
> - Structure: read the controls on screen as a short list ("a12 button Save") and act on them by id
> - Pixels: screenshot and click, still the fallback
>
> A few choices I made on purpose:
> - Structure is a tool the model calls, not a layer I wrapped around it. The model decides, and the harness stays thin.
> - Every structure action goes through the same safety gates as a click. Right before acting it looks the control up again, and if the window changed, nothing is sent.
> - It works in the browser and on the Linux desktop today. Windows is built but only tested offline so far.
> - It's off by default.
>
> Why off? Because I haven't measured it yet. With pixels only, Gemini scores 21 of 25 on my OSWorld-Verified subset. Every step now logs whether the model used code, structure or pixels, so the next run will show whether structure helps or just gets ignored. Hybrid stays opt-in until the numbers say otherwise.
>
> Measure first, then switch on.

Alternate opening line: "My computer-use agent stopped being vision-only last week. Here's why it's still off by default."
If run 1 has results by Tuesday, the "not measured yet" lines need updating.

## 4. LLM lying checker (moved out; the llm-lying channel was deleted)
- Checker marks coding agents' "done" claims as backed, contradicted or unverifiable. Covering Claude, Codex, Cursor first (his pick).
- v1 test set: 44 claims from Operon tickets Nov 26 to Dec 9 (33 backed, 3 contradicted, 8 unverifiable): `docs/handoff/2026-12-11/lying-checker/done-claims-test-set-v1.csv`.
- His separate claude.ai project "Reduce LLM Lying" grew it to 118 claims (88 backed, 26 unverifiable, 4 contradicted; new lie on PR #456 "Codex review on e54da36: clean"). Open there: add planted false claims before step 3 (he said yes, that project asked again).

## Files (in this repo)
- `docs/handoff/2026-12-11/handoff-for-local-claude.md` (this file)
- `docs/handoff/2026-12-11/linkedin-2026-12-15-hybrid/` (g1, g2 as PNG + SVG)
- `docs/handoff/2026-12-11/lying-checker/done-claims-test-set-v1.csv`
