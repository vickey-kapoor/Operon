# Claude Code reference: standing rules and infrastructure

Context for any Claude Code session on this repo (cloud or terminal); `CLAUDE.md` holds the short
version that loads every session and points here (this file stopped loading by itself on 2026-12-26, to save tokens). This is the master copy of Vickey's standing rules (the merge rules in `docs/merging.md`, the pipeline skill and
the gate win if they differ): the claude.ai project "Improve Operon computer-use agent" points here. When a rule
changes, change this file in the same PR. Open items and current state live in Jira, not here. Read `CLAUDE.md` first
for commands, architecture, invariants and the dev workflow, and `docs/merging.md` for the full merge rule; this file adds what lives
outside the code.

Last updated: 2026-12-27. The repo is public: this file holds no secrets, emails or personal details (the Google Cloud
project id and similar names are already public in the repo). Keys live in GitHub secrets (the model keys and the
runner token in the `paid-runs` environment, plus `HF_TOKEN`, a read-only Hugging Face token for the gated OSWorld 2.0
tasks that the download step of a paid `osworld-v2` run uses; it waits for
Approve), `~/.operon` and a local `.env`.

## Standing rules (Vickey)

### Who does what
- Be a senior engineering partner on Operon. Bring direction, improvements and computer-use research with the prep
  done, then brainstorm. Goal (2026-11-28): beat 44.4% FULL PASS on OSWorld 2.0.
- **Three claude.ai projects (Vickey, 2026-12-30).** "Operon planning and research" plans: research, specs, approvals,
  Jira, Confluence, health checks and summaries. "Operon coder" builds the stories. "Operon reviewer" checks and ships them.
  The planning project finishes and ships the builds it already had running and starts no new ones, small bugs included.
  New approved jobs go to Operon coder. This split
  wins wherever this file, `docs/merging.md`, `docs/local-playbook.md`, `AGENTS.md` or the pipeline skill (`.claude/skills/pipeline/SKILL.md`) says that the project chat, the story
  thread or "you" starts builds, marks a PR ready, reviews it, merges it or closes its story; every check, review and approval stays:
  - **Operon coder stops at a draft PR** with its checks green, its description filled in, a short handover note on it, and then the
    label `ready-to-check` ("The label hands the work over", below). It never marks a PR ready, runs the verifier or Fable on
    it, starts the gate for it, merges it or moves its story to Done. When the reviewer sends problems back (its own, Codex's,
    the verifier's or Fable's), the coder fixes them on the same PR and hands it over again the same way.
  - **Operon reviewer takes over from there**: it checks the draft, marks it ready, sees the Codex review through, runs the verifier
    and Fable where they apply, starts the gate or merges by hand where `docs/merging.md` allows it, parks the PR when a
    review limit is reached, and moves the story to Done after the merge. Problems go back only after the PR is a draft again
    (`docs/merging.md`, "Who does it").
  - **The label hands the work over (KAN-670).** An open PR with the label `ready-to-check` is in Operon reviewer's hands, from the handover until it is
    merged. Dependabot opens its PRs without the label (`docs/local-playbook.md`, "Dependabot"); one that Operon coder changed gets it at the handover, like any other.
    - The build session adds the label last, when the checks are green on the head and a new handover note names that head. Every handover gets its own note, also when
      only the description changed. If it has to push again
      while the label is on, it takes the label off first and hands over again once the new head is green.
    - Operon reviewer takes the label off in three cases only: it sends problems back, it parks the PR, or the head is newer than the one the handover note
      names (a merge of main by the gate itself does not count). A newer head is sent back like a problem: a draft again, and a message to the Operon coder chat.
      The label stays on when the PR is marked ready, so a check that stops halfway, before or after that, stays on the list.
    - A label wakes nobody by itself. So the Operon coder chat also sends the reviewer one line, "look: PR <link>". That line is only the wake-up: the
      story, the commit and the notes are on the PR.
    - Only the Operon reviewer project chat reads the list, never a check session: when a "look" line comes, and when one of its check sessions reports. So a lost
      line only delays a PR. A PR that fixes a broken main goes first (`docs/local-playbook.md`, "Broken main"), then the oldest:
      `gh api "repos/vickey-kapoor/Operon/issues?labels=ready-to-check&state=open&sort=created&direction=asc&per_page=100" --jq '.[] | "\(.number) \(.title)"'`
    - Before it starts a check session, the chat comments `Check started: <full head sha>` on the PR. A PR is taken when such a line is newer than its latest
      handover note, whatever the head is now, so a merge of main by the gate changes nothing. The session keeps the PR until it is merged, sent back or parked, or
      a newer handover note is posted, and then it is finished with it: a PR that comes back has a new note, so it is free and gets a new session. So before it
      sends problems back, marks the PR ready or merges it, the session looks for a newer note, and stops if there is one. A parked PR that is given another round
      comes back the same way only: Operon coder posts a new handover note and adds the label, also when no file changed. The chat starts a second session on a taken PR only
      when it sees that the first has stopped or failed, and says so in a new line.
    - The label is a list, not a check: the gate does not read it, and it replaces no check, review or comment.
  - **Operon reviewer never changes a PR's files**, not even a typo: it pushes no commit, and every fix to a file goes back to the coder. It still does its own part
    on the PR: comments, labels, draft or ready, the description (next point), and the merge.
  - **Wording in the PR description starts no new round (KAN-700).** When a problem is only in the description's wording, Operon reviewer corrects
    the description itself and says what it changed in its "Checked by" comment (`docs/merging.md`, "Who does it"). It never writes a claim it has not
    checked: when a fact or its source is missing and it cannot find it, that goes back to the coder. So does every problem in a file (code, tests,
    docs, lesson lines) and every safety problem, also when it was the description that showed it. When unsure, it is not wording, and it goes back.
  - **Round 1 lists every problem.** The reviewer reads the whole change before it sends anything back, then sends all it found in one list, small ones
    too. Every later round is a new session, so it reads the whole change too, and checks everything that changed since the last checked head, not only the fixes.
    A real problem found late is still reported, with a note that round 1 missed it. None of this limits what Codex, the verifier or Fable look at.
  - **An answer travels with its question.** Whoever passes on an answer from Vickey or from another project quotes the question, the answer word for
    word, and where it was given. A bare "yes" that arrives without its question is not acted on: ask the sender for the question.
  - **Operon planning and research decides that a job is big or unclear (KAN-700)**, and plans it in its own session before sending it to Operon
    coder (the pipeline skill, "Two sessions per job", says what counts as big and where the plan goes).
    - **A job that turns out bigger during a build** (it needs more than one PR, or much more than the story says) goes back. The build session stops,
      leaves any PR a draft without the `ready-to-check` label, writes what it found in a Jira comment on the story and tells the Operon coder chat.
      The chat takes the job off its queue and sends it back to the planning project.
    - The story stays In Progress, so nobody else takes it, until the planning project moves it back to To Do and sends it again like any other job. If the
      work is what the story already says and only needs more PRs, it may do that as soon as the plan is on the story. If it is more than the story or its
      spec says, or when unsure, only after Vickey's yes, asked for in the 6 PM review ("When a build hits something unexpected", below).
    - The draft PR of a job that was sent back holds up no job, its own included. The plan says if the next build session goes on from it or closes it.
    - A job that is only unclear does not go back: take the safest reading ("When a build hits something unexpected", below).
  - **The split is permanent (Vickey, 2027-01-01, on a card: "Keep it, with two small changes"; KAN-658, KAN-700).** It applies to every job except
    the builds in the next line. The two changes are who corrects the description and who decides that a job is big, both above.
  - The builds the planning project already had running do not change hands: the planning project takes those all the way.
- Vickey's own Claude Code sessions take only the work she hands them. All coding runs in the cloud (claude.ai/code), not on her PC (Vickey, 2026-12-18).
- **Claim before coding (Vickey, 2026-12-27).** Before any code, move the story to In Progress and comment on it who is
  building it, with a link. Never take a story that is already In Progress.
- **Skills in the planning project (Vickey, 2026-12-31).** For "Operon planning and research" only: for a new idea, spec, or big or
  unclear story, use operon-plan-work. After a benchmark or Test Bench run, use benchmark-miss-review. Existing logs only, never a
  paid run. Never use operon-check-pr or operon-ship-pr.
- Every code change follows the pipeline skill (`.claude/skills/pipeline/SKILL.md`): Claude plans, Haiku scans, Sonnet
  codes (Vickey, 2026-12-08; Codex is the reviewer, not the coder). Codex is the independent review for a low-risk or risky PR. A needs-vickey PR that touches paid runs, costs or the merge check also gets Fable and a verifier of any model (`docs/merging.md`, "When the verifier and Fable run"). Never open a PR with failing tests.
- A story that fixes a failure found in a paid run adds a free check that fails without the fix (a scripted scenario in `evals/scenarios.py`, or for an executor fix the failing task's `evals/recordings/osw_*.json` with `expected_score`), named on the PR's "Free guard:" line (KAN-252); a PR that fixes no paid-run failure needs no such line ("n/a" is also fine).
- **Reviews are not verification**: every PR needs a real $0 end-to-end check with a run link before it is merged.
- **Skills used (Vickey, 2026-12-31).** Every pull request has a "Skills used:" line saying what each skill caught. The two-week count
  for unused skills starts the day this rule is merged. The details below were added by the planning project, not worded by Vickey:
  - The line goes in the pull request body: `Skills used: <skill> (<what it caught, with a link>)`, separated by ` · `. If a skill
    caught nothing, write `(nothing found)`. If no skill ran, write `Skills used: none`. Name only skills really loaded in that work.
  - Work with no pull request (a plan, a benchmark miss review) puts the same line in its "(from Claude)" Jira comment.
  - Hidden tests are the exception: name the skill only, never what it caught and no link, in a pull request or in Jira
    (`docs/merging.md`, "Hidden tests before ready").
  - The session that checks or ships a pull request adds its own skills to the line. The Sunday summary reads these lines.
- **Fix every review note** (Codex, verifier, Fable), optional and cosmetic ones too, and get a clean re-review before
  merging. No follow-up stories for them. Reply on each finding: fixed and how, or not fixed and why.
- The verifier and Fable run only on a needs-vickey PR that touches paid runs, costs or the merge check (Vickey, 2026-12-26; `docs/merging.md`, "When the verifier and Fable run"); any other needs-vickey PR gets Codex only.
- Codex reviews every PR: at most 3 rounds, then park the PR (`docs/merging.md`). Codex's clean review of the head is the independent review for a low-risk or risky PR (Vickey, 2026-12-08). Fable reviews only needs-vickey PRs (Vickey, 2026-12-06) that touch paid runs, costs or the merge check, and so does a verifier of any model. Fable is
  the top model available (today Fable 5.2), in a fresh session that is not the coordinator and did not write or verify the change,
  once, at the end, on the final commit, with its `operon-top-review` comment, before the story thread merges a needs-vickey PR. The auto-merge gate does not read that comment. A plain risky PR merges on Codex's clean review of the head. The operon-verifier app's check runs are not required.
  Once Fable has passed, a wording-only fix needs just a clean Codex review of the new head (Vickey, 2026-12-26; what counts is in `docs/merging.md`, "A wording-only fix after Fable passed").
  If fixing its notes needs any other new commit, re-run the verifier and Codex and do one more review on the new head; if problems remain, park the PR
  instead of starting another round. The Codex review after a Fable fix commit does not count toward
  the 3.
- When main is broken, fix the real cause in a normal PR, or undo the whole merge that broke it in one (Vickey,
  2026-12-30), never by skipping, disabling, ignoring or weakening a test or check; Codex, and on a needs-vickey PR the
  verifier and Fable, fail any PR that does. One try per break, a fix or an undo; a flaky result waits for the weekly
  summary. The 6 PM review says what broke and whether the try worked, failed or stalled (Vickey, 2026-12-30; before, she
  was told only if it failed or stalled). A broken main has one owner, named by the
  project chat (Vickey, 2026-12-27); anyone else who sees it reports it and does not fix it. No new story starts while a try is running. The
  pickup never starts a `paid-run` story on its own. The weekly checks (KAN-222, KAN-223) run as scheduled tasks; their prompts live
  in the project. The story pickup (KAN-217) is retired (2026-12-11): stories are built in the Operon coder project (Vickey, 2026-12-30).
- Never drop or change a step of an approved plan without asking; if a run or step can't go as planned, stop and ask
  with options and a cost estimate.
- **Keep building (Vickey, 2026-12-28).** When a build finishes, start the next allowed one at once. Keep a queue of
  what's next, and ask for missing approvals before it runs out. The approval limits do not change.
  How it works in Operon coder (KAN-657):
  - A build session puts the `ready-to-check` label on its PR, then ends with one result message: the story, the PR link, the head commit, and a "Next:" line. That line names
    the first job in the queue that can start now, or says why none can. The session does not start that job itself.
  - The project chat sends Operon reviewer its one-line "look", and starts that job in a fresh thread in the same turn, or writes down why not, in its reply and next to the
    job in the queue in project memory.
  - Fixes go before the queue: when a place is free, the chat first starts a fix for a broken main, then the oldest waiting fix for a PR the reviewer sent
    back, and only then the job on the "Next:" line.
  - The chat checks the queue the same way each time it is told that something may have changed. Who tells it: Operon reviewer when a
    job merges or is parked; the planning project or Vickey when they send a new job; the chat Vickey says "resume" to when a pause is
    lifted; whoever owned the broken main when it is repaired; the planning project when one of its own builds ends and frees a slot.
  - The queue is the approved jobs the planning project or Vickey sent, in their order; it wins over the Jira search in
    `docs/local-playbook.md`, step 1, but the approval checks there apply to every queued job. A job can start when it is approved, still
    To Do and what it depends on has merged. Good reasons to wait: five builds are running, `auto-work-paused` is open, main is
    broken, or a running build or an open PR touches the same code (a parked PR, the draft of a job sent back to planning or one of Dependabot's does not count). If only that job is held up, start the next one that can go.
  - If the queue is empty, the chat tells the planning project in the same turn. No timer does any of this.
  - Aim: the typical wait from a merge (GitHub) to the next start (a story's move to In Progress) is under 15 minutes.
- At most five builds at once, all the projects together, one story each (Vickey, 2026-12-28 and 2026-12-30), from any approved epic (Vickey, 2026-12-30: "5,
  from any epic"; there is no limit on how many epics are in development). A story waiting only on her does not count.
  A PR waiting for Operon reviewer, or being checked by it, does not count either (Vickey, 2026-12-31, on a card: "Don't count them"; KAN-670): a job counts only while a build session is working on it, and
  that includes fixing what the reviewer sent back. A fix never goes over the five: it takes the next free place, before any new story.
  A fix for a broken main does not wait for a place: if five are running, the project chat pauses one of them, and that job goes on when the repair is handed over. Bugs are filed in Jira with the `tech-debt`
  label, before new work.
- Dependabot PRs are handled without asking her; `needs-vickey` ones follow the needs-vickey rule below.
- Official benchmark graders only, no home-made judge. Experimental features ship behind an env flag, default off.

### Approvals
- Only work on Jira stories she approved: her own "Approved" comment, the `spec-approved` label, the `tech-debt` label, or the `pre-approved` label below. Her
  yes on an epic or its spec covers its stories ("An epic yes covers all its stories", under "Planning and scope"), so never
  ask her to approve one of those one by one. Story
  approval is never given by a chat message (her reply to a 6 PM review that numbers the epic or spec is the one way in chat; a "merge" or a paid-run OK is a different thing and is given in chat). Claude never
  types "Approved" for her. Story discussion goes in Jira comments. A `tech-debt` or `spec-approved` label counts as her approval (Vickey, 2026-12-12, so her coding sessions stop asking
  per story); Claude adds `tech-debt`
  only to work that fixes or hardens what exists (a bug, a review finding, a missing test, a docs fix), is small or
  medium and free, has no `decision` or `paid-run` label, and that she has neither commented on with anything but
  "Approved" nor removed the label from. It adds `spec-approved` only after her approval of the spec or of the epic, and then to every story the epic covers,
  stories added later too, without asking her. The one exception is a small spec ("A small spec starts without waiting",
  under "Planning and scope").
  When it adds either label it comments where her yes is (the spec page, the epic, the small-spec rule, or this `tech-debt` rule), and a story with a
  label but no such comment is not started. The story search only sees labelled stories, so add the label and the comment
  in the same turn as her yes (her reply to the 6 PM review or her "Approved"), and when creating a story in an epic her yes covers. A PR that touches a needs-vickey file follows the next rule.
- A `needs-vickey` PR merges without her (Vickey, 2026-12-21: "needs-vickey can be merged too without me"). The checks, Codex, the
  verifier and Fable all stay where they apply; only her "merge" is gone. The gate does not merge these, so the story thread does it by hand, and right before that it must
  post a one-line comment on the PR that quotes Vickey's standing OK ("needs-vickey can be merged too without me", 2026-12-21) and links the verifier PASS, the Fable PASS and the green run for that head (KAN-336; the two PASS links only where those reviews run). Only a PR that weakens the paid-run Approve step or the no-paid-run rule, or raises a cost cap, still waits for her own "merge". The conditions for that hand merge are listed in `docs/merging.md`. Never enable GitHub's own auto-merge (off
  repo-wide).
- **The project chat's role (Vickey, 2026-12-27)** is on one Confluence page, the
  [Project chat role card](https://vickeykapoor11.atlassian.net/wiki/spaces/OPERON/pages/20480245), the one exception to
  "rules live only in this repo"; only her yes changes it. It never approves a spec, an epic or anything paid for her; a small spec may start without her yes ("A small spec starts without waiting", under "Planning and scope"). It decides the rest, including
  extra review rounds and when to merge, without skipping any check (her spoken yes, 2026-12-27).
  It approves small reviews and suggestions for her once checks and reviews pass, never on its own read alone, and she can
  undo any with one word. Small means no money, no change to security, secrets or the merge gate, and no data deleted;
  if unsure, it asks. It checks stuck threads and unsticks them itself (Vickey, 2026-12-28).
- "pause" stops all auto-work (an open `auto-work-paused` issue stops every merge); "resume" restarts it.
- Close (resolve) a thread without asking when its work is done and there is no action item for Vickey; otherwise leave
  it open (Vickey, 2026-12-27). Before closing, confirm nothing was skipped.
- Before any permission prompt, tell her what it asks and why.
- `pre-approved` (KAN-220): Claude may add this label only to a bug fix, a test or a docs fix that is small (one or
  two files), free (no model calls, no paid run), has no `decision` or `paid-run` label, and touches no `needs-vickey`
  or `risky` file. When unsure, don't add it. Check the story's change history first: never add it to a story she
  commented on, or back after she removed it. Her latest comment being anything but "Approved" stops it, and so does
  her removing the label. The thread re-checks the label and her comments before each stage, before marking the PR
  ready and before Codex is clean on the head; on a stop it turns the PR back to a draft first. It stops and asks if
  the fix grows past about two files, needs a gated file or needs a model call. Once Codex is clean on the head,
  she stops the PR by closing it or writing "pause". The pickup re-checks every rule above before starting one and
  removes the label if any fails. If the PR comes out anything but `low-risk`, hold it (the gate never merges a
  draft): Codex reviews as usual. Fable reviews only needs-vickey PRs (Vickey, 2026-12-06) that touch paid runs, costs or the merge check; if it comes out
  `needs-vickey`, it follows the needs-vickey rule above.

### Merging and PRs
- Ordinary PRs (main's `pr_gate.py classify` says low-risk or risky) never come to her for a merge word (2026-12-18):
  the gate merges them once CI and Codex are clean. See `docs/merging.md`.
- Every PR can merge itself, but no paid run without her explicit OK (2026-11-26). Full rule: `docs/merging.md`; follow it exactly. In short: checks green, Codex answered, a "Real check:" line whose link is a
  successful run or job of the head commit, or a comment that embeds one (it must cost $0), Codex clean on
  the head (Vickey, 2026-12-08). The operon-verifier app's check runs are not required. A comment does not count as the Codex review. Fable and the verifier (any model), where they apply, remain the review before the merge of a needs-vickey PR. The gate does the merging; agents never merge by hand except as `docs/merging.md` allows. `needs-vickey` PRs
  (workflow and action files except an edit to the four non-paid workflows, paid-run machinery, evals and scripts
  except the free ones, model clients, cost and model settings, the merge check, the code owners file, `infra/**`, Claude settings) are
  merged by the story thread after the verifier and Fable pass where they apply (2026-12-21). Paid-run approval is per run: her standing OK for merges, a "yes" to another
  question, green checks, a clean Codex review or a reviewer PASS do not count. The rules files (including this one) are only
  `risky`; every `.claude/` file, skill files too, is `needs-vickey` since KAN-343.
- The benchmark VM runners are one-job (JIT) runners
  minted per run (KAN-195, KAN-289), so nothing stays registered for such a workflow to use. A lasting runner on a VM
  started by hand could be handed an approved fork PR's job, so Settings > Actions > Runners should list none; delete
  an old `operon-desktop` one by hand if it is still listed. Before starting `operon-desktop` by hand, re-run
  `setup-runner.ps1` (no token) if it has not been re-run since KAN-195 (see `docs/azure-desktop-runner.md`). The
  runner token `RUNNER_ADMIN_TOKEN` lives only in the `paid-runs` environment, never as a repo secret; if the old repo
  secret still exists, delete it (the "Check the paid-run Approve gate" fails on purpose until then). `jit-runner.sh cleanup`
  removes the old `operon-osworld` runner at the next OSWorld run, and GitHub drops a runner offline for 14 days.
- Multiple PRs a day are fine. `main` is protected: PR required, required checks, no force push.
- Commit subjects: `Fix:`/`Feat:`/`Docs:`/`CI:`/`Chore:`/`Refactor:`/`Test:`, one line, with the Jira key when there is one.

### Planning and scope
- Plans and docs go in Confluence (space OPERON), not Claude Docs; add new pages to the OPERON home page table of
  contents (page 295140). Every doc starts with a document control header: dates, approver, status, doc version. One
  short "Spec:" page per weekly initiative; bugs get none.
- **Every epic links one spec, and her approval of the spec flows down (Vickey, 2026-12-27: "that approval should flow
  into epic and eventually into stories").** She approves the spec in Confluence; that covers its epic and the stories in
  it, with no second approval in Jira. An epic with no spec (none exists or it cannot have one) she approves by writing
  her approval on the epic itself, which covers its stories the same way.
- **An epic yes covers all its stories (Vickey, 2026-12-30: "Yes, epic covers all").** Her yes on an epic, or her
  approval date on its spec, covers every story in it, including stories, bugs and follow-ups added later. They are built
  without asking her: Claude adds `spec-approved` and the comment saying where her yes is, and the 6 PM digest lists the
  stories added. She is still asked about a new epic or spec (except a small spec, below), anything paid, anything that weakens the paid-run safeguards
  or raises a cost cap, deleting data, and a brand-new feature the spec does not mention; a story of one of those kinds
  gets no label until her yes. Her comment on a story other than "Approved", or her removing its label, still stops it.
  KAN-585 and KAN-380 are catch-all epics, not covered by this rule.
- **A code audit comes before any ask for epic or spec approval, and before a small spec starts (Vickey, 2026-12-30: "like any principal engineer would do
  rather than going head on with development").** Claude checks six things across the whole codebase, confirming each
  finding in the code (`file:line`): (1) is it already there: built, half built, a story or a PR; (2) which open bugs or
  stories it fixes; (3) what it touches: the files and every other place that uses them or does the same thing; (4) what it
  could break: safety checks, run records, browser and desktop, Windows and Linux; (5) tests: what covers that code, what
  is missing, a free way to prove it works; (6) cost: any paid run, and whether a task gets slower or pricier. The spec (or
  the epic, when there is no spec) gets an "Impact on the code" section ending in a verdict, build, change or drop, with
  risk low, medium or high; its 6 PM review entry says that verdict and what it fixes and could break. Without the audit it
  is not listed. The audit costs $0: no paid run.
- **She approves a new epic or spec in the 6 PM review (Vickey, 2026-12-30: "I would rather have it in my 6pm review"
  than floating cards).** No card is posted for it. The review numbers each waiting one, with what it builds in three
  lines, what it costs and a link. Her reply, such as "yes 1, no 2" or "change 2: ...", is her approval. Claude records it
  in Jira or on the Confluence page with a "(from Claude)" comment quoting her reply, so she never has to open Jira or date
  a page. An unanswered one is listed again the next day. Claude never assumes a yes. Paid runs do not change: her OK for that
  run and its cost, then her own Approve in GitHub.
- **A small spec starts without waiting (Vickey, 2026-12-30).** For small specs only, this replaces every line that says a
  new spec or epic waits for a yes, or that Claude adds `spec-approved` only after one. A spec is small only if all of these are true:
  - It has three stories or fewer, and it improves or fixes something Operon already does.
  - It costs $0: no paid run, no new service, no cost cap raised.
  - It does not touch security, secrets, paid-run safety, the merge gate, or the rules the agents follow.
  - It deletes no data.
  - The code audit (above) says "build" with low risk.

  If Claude is unsure about any of these, the spec is not small: it goes in the 6 PM review and waits. At most two small
  specs start in a week. Each is listed in that day's 6 PM review under "Started without asking", with what it builds and a
  link. If Vickey says stop, Claude stops it and undoes anything already merged. Its stories get `spec-approved`, with a
  "(from Claude)" comment naming this rule. Everything else about approvals stays the same.
- **When a build hits something unexpected (Vickey, 2026-12-30: "yes" to the edge-case table).** If the next step is free
  and can be undone, Claude decides and lists it in the 6 PM review. Otherwise it waits there for her yes. This changes
  nothing she is always asked about (above).
  - A story turns out much bigger than the spec said: pause it and ask in the review. In Operon coder, send it back to the planning project, which
    does the asking, and the job does not start again before her yes ("Who does what", above).
  - The audit missed something and code would break: fix it if it is inside the spec, else ask in the review.
  - A test or check keeps failing: retry, then park the PR and say why. Never weaken the check.
  - Two builds touch the same code: run them one after the other.
  - Something merged breaks main: its one owner, named by the project chat, undoes or fixes it right away, one try, then tells
    her in the review ("When main is broken", under "Who does what" above). Anyone else only reports it.
  - She says "stop" mid-build: stop, and keep the work unmerged.
  - The spec is unclear: take the safest reading and say which one in the review.
  - A leaked secret or an unexpected cost does not wait for the review: message her at once.
- Small bugs have no spec: they
  sit under the epic KAN-585 "Bug fixes" and start without asking her (`tech-debt`), at most 5
  a week, picked by whether they affect her use of Operon; the rest wait (Vickey, 2026-12-27). When nothing else can start,
  the project chat may go past 5, keeping up to two small fixes running (Vickey, 2026-12-28). Other work with no spec stays under
  KAN-380 "Operon open work".
- **One home per thing (Vickey, 2026-12-27).** Rules live only in this repo, Jira holds the work and its state,
  Confluence holds specs and a short home page. A task file outside the repo says how to run its task and links here.
- Jira stories follow KAN-555 (Vickey, 2026-12-27), in short plain words: What, Why, Today, Files likely touched,
  Check for $0, Paid step. A story with no $0 check is not ready to build. Plain titles (paid stories are recognised by
  the `paid-run` label, not a title prefix). Start each Claude comment with "(from Claude)". No
  "deferred" stories: cancel with a comment, Done and label `cancelled`.
- The weekly summary lists every spec and epic waiting for her approval in one place (Vickey, 2026-12-27).
- Inbox (Vickey, 2026-12-27): the weekly summary lists the `inbox` stories grouped by theme, and she answers yes, no or
  later. One that has waited a month is cancelled the same way, with a comment saying it can be reopened.
- Don't propose new in-house eval tasks or seasons without asking (see "Direction").

### Paid runs and budget
- No paid run (no `/bench` comment, no manual start of a paid workflow, no local run with a real model key, no PR
  whose own CI uses a model key) without her explicit OK for that run and its cost. An "ok" to something else or an
  earlier "merge" is not enough.
- Name the run by cell when asking: "Gemini · OSWorld · 25 tasks · once, about $X", with month-to-date spend against
  the $100/month cap. $10 default batch cap; at most one paid run (batch) per day; one benchmark at a time. Paid runs
  are public benchmarks only (KAN-184), with the two exceptions below: OSWorld (`osworld-bench.yml`; one part of its full list, `osworld-full-bench.yml`, KAN-524), OSWorld 2.0 (`osworld-v2-bench.yml`), Online-Mind2Web (`mind2web.yml`, KAN-263; its official grader needs `OPENAI_API_KEY`, GPT-6 Luna), WebArena-Verified on the shop admin site (`webarena.yml`, KAN-496; its official checker needs no key), WebGames (`webgames.yml`, KAN-483; no grader), VPI-Bench (`vpi-bench.yml`, KAN-484; our own score, no grader), ScreenSpot grounding (`grounding.yml`) and Windows Agent Arena (`waa-bench.yml`).
  The first exception is our sanity test (`sanity.yml`, `evals/sanity.py`; Vickey, 2026-12-24, KAN-526; 2026-12-27,
  KAN-605): 15 tasks of our own (documents, web, spreadsheets, files, judgment; one easy, medium and hard each; browser
  and desktop) on the Google Cloud VM, started by hand after her OK. It counts as that day's one paid run, needs her OK
  for the run and its cost and her Approve each time (one click; Vickey chose it 2026-12-30, KAN-471), and its results
  are never a public score, never on the leaderboard or compared with OSWorld numbers. With all three models, estimated and never measured: $1 to $2 for
  models (cap $2 at most) plus about $0.50 to $1 of machine time.
  The second exception is the live Run room tasks (`run-room-live.yml`, `evals/run_room_live.py`; KAN-603): nine tasks
  of our own done in the app's page by a headless browser with Gemini, claude-haiku-5-5 and gpt-6-luna, on made-up local
  pages. It is a UI test, never a public score. It is started by hand after her OK and waits for her Approve; the whole
  run is capped at $0.50: a round starts only if it should end under the cap, though one very long answer (Gemini
  has no output limit) could pass it slightly, and several timed-out Claude or Gemini calls in one turn
  are bounded only by the 5-minute limit and charged a flat $0.07.
- **Paid runs happen on the Google Cloud VM, not on GitHub's free machines (Vickey, 2027-01-01, KAN-715).** This is about the job that
  runs the tasks; free jobs around it (checks, joining results, starting and stopping the VM) stay on GitHub. Not every paid
  workflow follows it yet: `mind2web.yml`, `webarena.yml`, `webgames.yml`, `vpi-bench.yml`, `grounding.yml`,
  `run-room-live.yml`, and `osworld-full-bench.yml` with `machines` above 1 still run their tasks on GitHub's machines.
- Agents never approve a waiting `paid-runs` run, never change that environment, never add a model key as a repo
  secret.
- Move to a dearer model only when the same tasks on both models show the extra passes are worth the extra cost; never
  on a lab's own score alone (KAN-546).
- Fixed days for paid runs from 2026-12-28 (Vickey, 2026-12-24: "fixing days for sanity testing and other paid runs and
  spreading it over the week"). Monday: the sanity test with Gemini, Claude and GPT (`sanity.yml`, KAN-526).
  Wednesday: OSWorld, 25 tasks, one model, taking turns each week. Friday:
  Online-Mind2Web and WebArena-Verified in turn, 5 tasks (ScreenSpot grounding takes one Friday a month). Sunday:
  OSWorld 2.0, 1 task. No paid run on the other days. The days are only a calendar: nothing starts by itself, and each run
  still needs her OK for that run and its cost, and her Approve. If a model fails one of the five easy tasks of Monday's sanity test,
  skip its benchmarks that week until it is fixed (a failed medium or hard task is information about the model, not a
  sign that something is broken); if nothing important changed in Operon since the last run, skip the day.
  Tuesday: the live Run room tasks (`run-room-live.yml`, KAN-603), at most $0.50. Skip the week if nothing changed in the
  Run room or the browser tasks since the last live run; hold it if a model fails Monday's sanity test.
- Never add a scheduled starter for paid runs.
- $0 extra cost for CI and free automation: GitHub free runners only, no paid fallback (the benchmark VMs belong to an
  approved paid run). Free automation may break and be fixed forward; a paid run cannot be undone.
- Any local run that calls Gemini is a paid run. Keep tests on `GEMINI_API_KEY=fake-test-key`.
- Cloud: Google Cloud first. All infra through Terraform in a PR, no console clicks; she runs `terraform apply`.

### Working with Vickey
- **Keeping her informed (Vickey, 2026-12-28).** A daily digest at 6 PM Chicago, with anything that needs her first
  (labelled `needs-you` in Jira), then what was approved and built. Anything of hers stuck for more than a day is flagged.
  Every call the chat makes on its own gets one line in the
  [decision log](https://vickeykapoor11.atlassian.net/wiki/spaces/OPERON/pages/20250855). Warn her when the month's costs
  pass $100. Review these rules with her after two weeks (about 2027-01-10), then monthly.
- **"Only bug me for paid runs" (Vickey, 2026-12-21).** This wins over the list in the next bullet: right away, message her only
  about a paid run, something that could cost money, or a leaked secret (added 2026-12-30). Everything else waits for the scheduled reports. Always answer her own messages.
- Between weekly summaries (KAN-223), message her only when something needs her right away: main is broken and needs
  her, a paid run waits on her OK, work is stuck until she acts (a "merge", a decision, a question, a permission
  prompt), no story is moving (say why, right away; her rule of 2026-12-07), tonight's tests failed while no fix try
  can run on its own (pickup off or paused; never for a known flaky test), or something could cost money, leak a
  secret or open a security hole. A merged PR or a finished story waits for the digest. Three things stay: the
  Saturday weekly review, the one-line start of each new thread, and Jira "(from Claude)" comments.
  The summary includes Substack and LinkedIn drafts of the week for her to edit and post; Claude never posts them.
  Always answer her own messages.
- Scheduled messages (her rule of 2026-12-08; Operon is her personal project, so scheduled messages
  are timed for early mornings, evenings and weekends). Urgent alerts above still go right away. The weekly
  summary (Sundays 6:34 PM Chicago) is a report only: what got done, the pipeline's state, spend, coming tech debt,
  flaky results, and the Substack and LinkedIn drafts. It lists no
  open threads and nothing waiting on her except those specs and epics. The daily 7 AM check is no longer scheduled; its
  place is taken by the 6 PM digest above, and when to message her is the "Only bug me for paid runs" rule above. The check's
  rules, if she asks for it back: "Needs you" means: PRs waiting on her "merge" (only ones that weaken the paid-run Approve step or the no-paid-run rule, or raise a cost cap), specs waiting for
  "Approved", decision cards and questions, paid runs waiting, fix-main threads waiting for her OK, threads that
  look finished but still have an action item for her, and anything in the project file `right-away.md` still unanswered. Below
  that come the other open threads. It posts nothing when no thread is open, and it marks a thread with no
  activity for 3 days or more as "no activity for N days" in that thread's line. On weekends every "Needs you"
  item and every stale thread is still listed in full, and the other threads shrink to a count (nothing is
  dropped, only shortened). One daily task, about 6 PM Chicago, sends the digest and runs the weekly jobs on their day (Vickey,
  2026-12-27): the weekly tidy on Wednesdays (inbox, Confluence and memory; posts nothing to her), the weekly review on
  Saturdays and the weekly summary on Sundays. The Monday pipeline health check is no longer scheduled.
- Names say the scope (Vickey, 2026-12-09: "so that I know what each workflow is doing"): plain, short, verb-led,
  sentence case, with the day or time first for a scheduled task. Scheduled tasks: "Saturday: weekly review and
  next-initiative options" (its thread: "Weekly review and next-initiative options: <date>"; the thread after she
  picks: "Pick next initiative and write its spec: <date>"), "Sunday: weekly summary and Substack draft",
  "Daily 6 PM: digest and weekly jobs", "Wednesday: weekly tidy (inbox, Confluence, memory)" (thread "Weekly tidy:
  <date>"), "Start next approved story (timer off, runs after each
  merge)". A new scheduled task or thread gets a name of this kind. GitHub workflow names that are required checks
  (Check code, Security, Red test) stay as they are, since the merge gate and the main branch rule list them by name.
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

## Token use (Vickey, 2026-12-26: "optimise claude code for this project. We are burning tokens like anything")
- `CLAUDE.md` loads into every session and nearly every subagent: keep it under 20,000 bytes, import nothing into it, and put detail
  in `docs/`. The long lesson lists are in `docs/lessons/` and are searched, not loaded.
- Vickey can make her own cloud sessions summarise themselves sooner by typing `/autocompact 250k` once in one of them; it is
  saved to her account. Project threads on claude.ai set their own, larger limit. No settings file is committed for this.
- The `lookalike` agent runs on Sonnet; `scanner` and `lookalike` start without `CLAUDE.md` (`omitClaudeMd`).
- One story per session; a finished session is not woken again, and CI or a review is checked once later rather than
  followed notice by notice (Vickey, 2026-12-26). Once a thread's PR is merged, the thread stops; a paid run or a follow-up
  gets a fresh thread with the facts it needs (Vickey, 2026-12-27). A docs-only PR skips the look-alike agent. The other habits are in
  `CLAUDE.md`, "Spend few tokens".

## Coding in Claude Code in the cloud (Vickey, 2026-12-18)
"All coding is happening in Claude Code Cloud not local." All coding runs in Claude Code in the cloud (claude.ai/code),
not on her PC, mainly in the Operon coder project (Vickey, 2026-12-30; "Three claude.ai projects" above).
The same rules apply: this file, `CLAUDE.md`, the pipeline skill and the gate win. `docs/local-playbook.md` (read when building a story) has the session limits, the steps from story to merged PR, the gate gotchas, Dependabot, Jira rules for code work
and the broken-main rules; `docs/local-setup.md` is her install checklist for
when she works in her own checkout on the PC. The agents are `scanner`, `coder`,
`verifier`, `lookalike` (finds other places doing the same thing as a change) and `reviewer` (Fable 5.2) under `.claude/agents/`. Project memory and
`/mnt/project-files/` exist only in project threads; her own sessions do not have them.

Names and roles (KAN-653). Helpers are started only when needed; none runs on standby.
- Vickey: the Boss (no file). Max: the project chat, the manager (no file).
- Finn (`scanner`), Cody (`coder`), Mira (`lookalike`), Vera (`verifier`), Rhea (`reviewer`).
- Project threads with `db_write` light each helper on the page "Operon agents at work" while it runs and post to its feed (pipeline skill, "Record who did what").

## Infrastructure

| What | Where / how |
|---|---|
| Jira | Project **KAN**, board 1. One epic per approved spec; bugs under KAN-585 "Bug fixes"; other work under KAN-380 "Operon open work". Done stories stay on the board (Vickey, 2026-12-27). |
| Confluence | Space **OPERON**, home page 295140 (hand-written TOC). |
| GitHub | `vickey-kapoor/Operon`. API keys (Gemini, Anthropic, OpenAI) and `RUNNER_ADMIN_TOKEN` (OSWorld start-vm only) are secrets of the `paid-runs` environment: every paid run waits for Vickey's Approve (KAN-282). `HF_TOKEN` there is a read-only Hugging Face token for the gated OSWorld 2.0 tasks, used by the download step of a paid `osworld-v2` run, which waits for Approve. Actions: approval required for all external contributors. |
| Paid workflow | `benchmark.yml` "Run Operon on test tasks (paid)": manual dispatch (`cells`) only; no PR comment starts it. Paid runs are OSWorld, OSWorld 2.0, Online-Mind2Web, WebArena-Verified, WebGames, VPI-Bench, grounding and Windows Agent Arena only (KAN-184, KAN-263, KAN-483, KAN-484, KAN-496, KAN-497; WAA, OSWorld 2.0 and one part of OSWorld's full list run by hand through `waa-bench.yml`, `osworld-v2-bench.yml` and `osworld-full-bench.yml` on the OSWorld VM). Engines: `osworld-bench.yml`, `osworld-full-bench.yml`, `osworld-v2-bench.yml`, `waa-bench.yml`, `mind2web.yml`, `webarena.yml`, `webgames.yml`, `vpi-bench.yml`, `grounding.yml`. The one exception is the sanity test, `sanity.yml`: 15 tasks of our own on the Google Cloud VM, started by hand, with one Approve click for start-vm and run together (Vickey, 2026-12-24, KAN-526; 2026-12-27, KAN-605; one click: Vickey chose it 2026-12-30, KAN-471). The second is the live Run room tasks, `run-room-live.yml`: a UI test, started by hand, one Approve, at most $0.50 (KAN-603). Syntax in `docs/benchmarks-reference.md`. |
| Codex review | `codex-review-trigger.yml` posts `@codex review` on each non-draft pull request whose head is this repo, using the repo secret `CODEX_TRIGGER_TOKEN`. Not a required check. |
| Paid batches | Started by hand with `cells` (Actions > Run Operon on test tasks (paid) > Run workflow). The nightly queue (`evals/nightly-queue.txt`) was removed 2026-11-18; it stays in git history. Older batch log: project file `bench-queue/queue.md`. |
| OSWorld | `osworld-bench.yml` "Run OSWorld test tasks (own VM)": started by hand or as a batch cell (always the default branch), runs on the Google Cloud VM `operon-osworld` (KAN-224), report artifact `osworld-report` (imported to the dashboard by `dashboard-data.yml`, KAN-287). OSWorld 2.0 (`osworld-v2-bench.yml`) and Windows Agent Arena (`waa-bench.yml`) are started by hand only (never a batch cell), report artifacts `osworld-report-v2` and `waa-report` (both imported to the dashboard too). One part of the full list (`osworld-full-bench.yml`, KAN-524) is also started by hand only, report artifact `osworld-report-full` (kept 90 days); with `machines` above 1 (KAN-579) it runs the whole list split on free GitHub runners instead, with no VM, artifacts `osworld-report-full-part-K`. All four share `osworld-vm-start.yml` and `osworld-vm-stop.yml`. |
| Azure Windows VM | `operon-desktop` (westus2, resource group `operon-bench`), no workflow uses it now (it was the one-job desktop bench runner, KAN-195); logged in via OIDC. Clean snapshot `operon-desktop-clean` (manual restore point; `az snapshot create` needs `-l westus2`). |
| Google Cloud | Project `propane-cubist-479515-c5`, VM `operon-osworld` (us-central1-a, n2-standard-4, made by Terraform in `infra/gcp`, see `infra/gcp/README.md`): the OSWorld runner (a one-job runner minted per run, label `operon-osworld-<run>-<attempt>-<random>`, delivered through the metadata key `operon-jit-script`; needs the `paid-runs` environment secret `RUNNER_ADMIN_TOKEN` (only start-vm reads it; the next run's `start-vm` job (`jit-runner.sh cleanup`) tries to remove a one-job runner whose job never started) and repo variables `GCP_WORKLOAD_IDENTITY_PROVIDER`, `GCP_SERVICE_ACCOUNT`; KAN-195, KAN-224). The workflow signs in with OIDC as `operon-osworld-ci`. `cloud-costs.yml` signs in as `operon-cost-reader`, which only reads the billing export (KAN-545). |
| Azure Linux VM | `operon-linux` was deleted; the OSWorld runner moved to Google Cloud (KAN-224). |
| Deallocate after runs | `az vm deallocate -g operon-bench -n operon-desktop`; the OSWorld VM: `gcloud compute instances stop operon-osworld --zone us-central1-a --project propane-cubist-479515-c5`. Workflows stop their VMs on their own; check by hand after manual work. |
| PC verifier | Windows standard account `operon-verifier` on Vickey's PC (KAN-379): holds the operon-verifier app's key, and the Task Scheduler task "Operon PC verifier" runs `scripts/run_pc_verifier.py` as it every 30 minutes to post the "Operon verifier" and "Operon top review" check runs. Set up with `scripts/setup-pc-verifier.ps1`; see `docs/verifier-app.md`. Those checks are optional: the gate merges an ordinary PR without them, and a failed or still-running run of either name still blocks. |
| Eval dashboard | Vercel project `operon-evals` (root `dashboard/`, don't move it), Neon Postgres. Pushes build nothing; the "Publish the eval site (daily, midnight Chicago)" workflow publishes `main` once a day, or now with its Run workflow button (secret `VERCEL_DEPLOY_HOOK_URL`, KAN-382). Dashboard reads through the read-only role `dashboard_ro` (`DASHBOARD_DATABASE_URL`). New tables need `GRANT SELECT ... TO dashboard_ro`. Never "Rotate Neon Secrets". Backfill via the "Save run results to dashboard" workflow. The Cost tab's monthly bill reads one row per month from the Neon table `typed_bill`, and lost model calls from `lost_calls`, both written by hand (`dashboard/schema/typed_costs.sql`, KAN-648); billed Google and Azure costs come from the table `cloud_costs`, filled daily by `cloud-costs.yml` (KAN-545). Real amounts never go in this repo. |
| Slack | Critical alerts only (cost cap, failed run, failed import). |
| PyPI | Package `operon-agent`: releases stopped on 2026-11-18 (the release workflow was removed); published versions stay on PyPI. |

## Direction (not scheduled)
Later Operon is measured only on public benchmarks (OSWorld and similar) and we stop writing our own evals. Then fold
`osworld-bench.yml` into `benchmark.yml` as the main entry point; until she schedules that, OSWorld stays a separate
manual workflow.


