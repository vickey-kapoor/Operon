# The "Real check:" line (KAN-298)

Every PR the gate merges needs a "Real check:" line in its description. It is a link to a real $0 run of the
change (a successful workflow run or job of the head commit, or a comment that embeds one; see below), plus a few words on what the run showed.

A real run is one of:

- a real end-to-end test run (desktop e2e, browser e2e, Windows e2e) with a scripted model;
- a GitHub dry run of the workflow or script you changed;
- a replay of real data (a saved run, a recording) through the changed code.

On a docs-only PR the browser, desktop, Windows and Run room jobs pass without running anything (KAN-669), so link
the run or a job that did run, such as "Test (Python 3.14)" or "Scripted evals", and never name those jobs as proof.

It is never a paid run. Unit tests and reviews alone do not count. The gate checks the line, then checks the link
against GitHub: it must be a successful workflow run or job of the pull request's head commit, or a comment that
embeds one. A commit URL does not count. A run or job of an older commit does not count, even when the line also
links the head (one exception: a carried review, below). When the link names a job, that job is what counts, including when the workflow run was cancelled
(a cancelled run can contain a failed job). A comment that only describes a replay, with no run or job URL in it,
does not count. If the run, the job or the mergeable state cannot be read, the gate does not merge. The verifier
still opens the link and checks that the run really shows the change. A branch that conflicts with main
(`mergeable_state` dirty) is not merged either. A branch that is only behind main can merge:
the setting "Require branches to be up to date before merging" is off (KAN-655, 2026-12-30). If GitHub still says
`mergeable_state` behind, as it did while that setting was on, the gate does not merge: the sweep asks GitHub to
update the branch with the expected head SHA and leaves one note
per head. The pull_request runs of that token's update stop at `action_required`, so the sweep starts
the free required workflows on the new head (`ci.yml` only unless a full run already covers that commit).
It starts none of the three (`ci.yml`, `security.yml`, `red-test.yml`) when the head's own pull request run of
`ci.yml` is queued, running or passed (a person's push).
A head already replaced by a newer push is skipped. The updated head is a new commit and needs its own
Real check, unless Codex's clean review carries over to it: when the later commits leave the pull request's own
changes unchanged (for example a clean merge of main), that review and its Real check still count (KAN-338).

## Where to put it

On its own top-level line: starts at column 0, no indent, no quote mark. One list marker and/or one heading mark
may come before the words (for example `- ## Real check:`), bold or italic around the words is fine, and any
letter case works. Put it near the top. The gate stops reading, so a line after it cannot count, at the first
code block (``` or ~~~ fences both count), quote, raw HTML tag (a bare `<word>` reads as one) or unmatched
backtick. A code span such as `<path>` is fine. An HTML comment before the words does not count.

## Good examples

```text
Real check: https://github.com/vickey-kapoor/Operon/actions/runs/12345678901 (desktop e2e job) typed the text into xterm and the file matched.
Real check: https://github.com/vickey-kapoor/Operon/actions/runs/12345678902 (dry run of the workflow) printed the expected labels for the PR.
- **Real check:** https://github.com/vickey-kapoor/Operon/actions/runs/12345678903 replayed the saved run through the new code and the report matched.
```

## Lines that do not count

- `Real check: I ran the unit tests and they pass.` There is no link, so the gate cannot tell a real run from a claim.
- A "Real check:" line inside a code block. The gate treats code as literal text and stops there.
- A "Real check:" line placed after a code block in a Proof section. The gate stops reading at the first code block,
  so a line after it is never seen. Move it above.
  The PR template puts Real check above Proof for this reason (KAN-302).
- A line wrapped in backticks. The backtick before "Real" breaks the match.
- A leftover placeholder such as `<id>` in the link. A bare `<word>` reads as raw HTML and stops the scan.
- A link to a commit, for example `https://github.com/vickey-kapoor/Operon/commit/<sha>`. That is not a run.
- A workflow run or job of an older commit than the pull request's head (unless the review carried over, see above).
- A comment whose embedded runs are of an older commit, or that embeds no workflow run at all.

## If it is missing

The gate does not merge the PR. When the line is the only thing missing (other checks, markers and label are
fine) and auto-work is not paused, the sweep leaves one note per head commit (a new commit gets a new note). Add
the line to the description; the next sweep can then merge the PR. The verifier still opens the link.
