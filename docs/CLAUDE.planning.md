# Planning project rules: messages, names and the `pre-approved` label

Moved here word for word from `docs/CLAUDE-CODE-REFERENCE.md`, so it is read when needed instead of loading every session. "Only bug me for paid
runs" (Vickey, 2026-12-21), in that file, wins over the first bullet of "Messages". The name starts with `CLAUDE.` on purpose: the gate rates such files `risky`, as it does the other rules files.

## Messages

- Between weekly summaries (KAN-223), message her only when something needs her right away: main is broken and needs
  her, a paid run waits on her OK, work is stuck until she acts (a "merge", a decision, a question, a permission
  prompt), no story is moving (say why, right away; her rule of 2026-12-07), tonight's tests failed while no fix try
  can run on its own (pickup off or paused; never for a known flaky test), or something could cost money, leak a
  secret or open a security hole. A merged PR or a finished story waits for the summary. Five things stay: the
  daily 7 AM "list what needs Vickey" check (see "Scheduled messages" below), the Saturday weekly review, the pipeline health
  report (Mon and Thu) in its own thread, the one-line start of each new thread, and Jira "(from Claude)" comments.
  The summary includes Substack and LinkedIn drafts of the week for her to edit and post; Claude never posts them.
  Always answer her own messages.
- Scheduled messages, one job each (her rule of 2026-12-08; Operon is her personal project, so scheduled messages
  are timed for early mornings, evenings and weekends). Urgent alerts above still go right away. The weekly
  summary (Sundays 6:34 PM Chicago) is a report only: what got done, the pipeline's state, spend, coming tech debt,
  flaky results, the Substack and LinkedIn drafts, and one line "daily 7 AM check ran N of 7 days" (it
  counts every run, silent ones too, from the run-time log, the project file `usage/runtime-log.md`). It lists no
  open threads and nothing waiting on her. The daily 7 AM check (7 AM Chicago, every day, weekends too) is
  the one regular place for what needs her now. "Needs you" means: PRs waiting on her "merge" (only ones that weaken the paid-run Approve step or the no-paid-run rule, or raise a cost cap), specs waiting for
  "Approved", decision cards and questions, paid runs waiting, fix-main threads waiting for her OK, threads that
  look finished (she OKs every resolve), and anything in the project file `right-away.md` still unanswered. Below
  that come the other open threads. It posts nothing when no thread is open, and it marks a thread with no
  activity for 3 days or more as "no activity for N days" in that thread's line. On weekends every "Needs you"
  item and every stale thread is still listed in full, and the other threads shrink to a count (nothing is
  dropped, only shortened). Other task times (Chicago), one task per day (Vickey, 2026-12-21: "spread my tasks over entire week", "no 2
  task should fall on same day"): pipeline health Mondays and Thursdays 6:07 PM (posts in its own thread), inbox
  tidy Tuesdays 9:13 PM, Confluence tidy Wednesdays 9:22 PM, memory trim Fridays 9:19 PM, Saturday weekly review
  Saturdays 6 AM; the inbox tidy, Confluence tidy and memory trim post nothing to her.

## Names

- Names say the scope (Vickey, 2026-12-09: "so that I know what each workflow is doing"): plain, short, verb-led,
  sentence case, with the day or time first for a scheduled task. Scheduled tasks: "Saturday: weekly review and
  next-initiative options" (its thread: "Weekly review and next-initiative options: <date>"; the thread after she
  picks: "Pick next initiative and write its spec: <date>"), "Sunday: weekly progress summary and Substack draft",
  "Daily 7 AM: list what needs Vickey", "Mon and Thu 6 PM: check the pipeline is healthy", "Wednesday 9 PM: tidy
  Confluence pages" (thread "Tidy Confluence pages: <date>"), "Friday 9 PM: trim project memory" (thread "Trim
  project memory: <date>"), "Tuesday 9 PM: sort new ideas into the inbox", "Start next approved story (timer off, runs after each
  merge)". A new scheduled task or thread gets a name of this kind. GitHub workflow names that are required checks
  (Check code, Security, Red test) stay as they are, since the merge gate and the main branch rule list them by name.

## The `pre-approved` label

- `pre-approved` (KAN-220): Claude may add this label only to a bug fix, a test or a docs fix that is small (one or
  two files), free (no model calls, no paid run), has no `decision` or `paid-run` label, and touches no `needs-vickey`
  or `risky` file. When unsure, don't add it. Check the story's change history first: never add it to a story she
  commented on, or back after she removed it. Her latest comment being anything but "Approved" stops it, and so does
  her removing the label. The thread re-checks the label and her comments before each stage, before marking the PR
  ready and before Codex is clean on the head; on a stop it turns the PR back to a draft first. It stops and asks if
  the fix grows past about two files, needs a gated file or needs a model call. Once Codex is clean on the head,
  she stops the PR by closing it or writing "pause". The pickup re-checks every rule above before starting one and
  removes the label if any fails. If the PR comes out anything but `low-risk`, hold it (the gate never merges a
  draft): Codex reviews as usual. Fable reviews only needs-vickey PRs (Vickey, 2026-12-06); if it comes out
  `needs-vickey`, it follows the needs-vickey rule above.
