## What and why

<!-- One or two sentences. Jira key if there is one. -->

## Real check

Real check: <!-- Required for every PR the gate merges (KAN-298). A link to a successful workflow run or job of this PR's head commit, or a comment that embeds one (a commit URL or a run of another commit does not count), and what it showed. The run must cost $0: a real end-to-end test run, a GitHub dry run, or a replay of real data. Never a paid run. Unit tests and reviews alone do not count. Name the source of each claim here (the run link and what it showed) or say "not checked". Put it on its own top-level line, before any code block, quote or HTML. It sits above Proof so a code block in Proof cannot hide it. -->

## Proof

<!-- Required for a behavior change (anything under src/). One or more of: tests that fail without this change (`path::test_name`); CI evidence: link to the run's browser-e2e-evidence / desktop-e2e-evidence artifact; screenshots from the test fixture site or test container only, never a real desktop. Docs-only or tests-only: write "n/a (docs/tests only)". Every claim names its source (the commit and the command output behind it) or says "not checked". -->

Free guard: <!-- KAN-252. For a PR that fixes a failure found in a paid run: the scripted scenario in evals/scenarios.py that fails without the fix, or the osw_*.json recording kept with expected_score. Not needed for a PR that fixes no paid-run failure; "n/a" is also fine. -->

Caused by: <!-- KAN-656. Optional. For a PR that fixes a bug that an earlier merged PR caused: that PR's number with a number sign, several with commas. Leave empty otherwise. -->

## Risk?

<!-- What could break, and how to undo it. "Low" is a fine answer. -->
