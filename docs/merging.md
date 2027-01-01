# Merging

The full merge rule, moved out of `CLAUDE.md` word for word (2026-12-26). Read it before you open a PR, mark one ready, review one or merge one. Where another file says `CLAUDE.md` "Merging", it means this file.

**Who does it (Vickey, 2026-12-30).** Where this file says the story thread or the project chat marks a PR ready, reviews, parks or merges it, that is Operon reviewer, never the Operon coder thread that built it (`docs/CLAUDE-CODE-REFERENCE.md`, "Three claude.ai projects", which also has the exceptions).
- **Only Operon reviewer marks a PR ready (KAN-658).** Nothing in GitHub knows if it looked: the gate skips a draft and can merge any
  ready PR. So a builder opens every PR as a draft, and turns one that is ready by mistake back to a draft at once.
- **Before it marks a PR ready, the reviewer comments one line**: `Checked by Operon reviewer: <full head sha>, round <n>, <k> problems sent back so far`
  (`k` counts its own, Codex's, the verifier's and Fable's, but not wording it corrected itself). If it corrected the description, the comment also says what
  it changed; a correction made after that comment gets a new one, with the same head and round. A new head needs a new look and a new line, except a clean merge of main that the gate
  made itself (`update-branch`, when GitHub reports a ready PR as behind). All projects post
  from the same GitHub account, so the line is a record, not proof, and it replaces no check below.
- **Problems go back on a draft.** The reviewer turns the PR back to a draft first, then takes the `ready-to-check` label off and sends the problems. What it finds
  in its own check goes in one list in round 1. It never pushes a fix itself (`docs/CLAUDE-CODE-REFERENCE.md`, "Three claude.ai projects"). The builder checks that it is a draft
  before each push (and turns it back itself if not), or the gate may merge the fix without a second look.
- **Wording in the description does not go back (KAN-700).** When a problem is only in the wording of the PR description, whoever found it, the
  reviewer corrects the description itself, and no new round starts. It never writes a claim it has not checked: a fact or source that is missing and that it cannot find
  goes back to the coder, like every problem in a file and every safety problem. When unsure, it is not wording, and it goes back.
  - A correction changes no file and no commit, so a clean Codex review or a PASS of the head stands, with two exceptions:
    - A review that is not clean, or gave no PASS, because of the description: after the correction that reviewer looks at the same head again, and must be
      clean or pass. For Codex, comment `@codex review` and say what changed. The gate does not merge while Codex's last finished review of the head has findings.
    - A correction that adds or changes a claim (more than a typo, grammar, a clearer sentence, or a broken link or wrong file name put right): the verifier and Fable
      each run again if they had already passed. If the PR is ready, turn it back to a draft first, so the gate cannot merge it with the wrong claim,
      and mark it ready again after the new "Checked by" comment.
  - These extra reviews count toward the review limits below, like any other.

**When the verifier and Fable run (Vickey, 2026-12-26, to save tokens: approved token-audit fix F).** This wins over
every other place that says a needs-vickey PR gets a verifier or Fable. Both run on a needs-vickey PR only when it touches:
- a paid run: a workflow that uses the `paid-runs` environment or can start one that does, the code such a workflow runs, or `infra/`;
- a cost: a cap, a price, a model id or default, or how spend is counted;
- the merge check: the gate, its scripts and tests, `docs/merging.md` and the other rule files' merge or paid-run rules, any `.claude/` file (the reviewers and the pipeline skill are defined there), or the code owners file.

When unsure, run both. Every other needs-vickey PR (for example a free workflow) gets Codex only:
its clean review of the head stands in for both. There, "the verifier and Fable passed" below means Codex is clean on the
head, and the comment before the hand merge says "no verifier or Fable: touches no paid run, cost or merge check" in
place of those two links.

**Hidden tests before ready (Vickey, 2026-12-30, on a card: "Reviewer runs them"; KAN-660).** A PR that changes anything
under `src/` is marked ready only after the hidden tests passed on its head commit. They are ten free scripted checks of the
agent loop in the private repo `vickey-kapoor/operon-hidden-tests`, so the agent that wrote the code cannot fit it to them.
- Operon reviewer runs them, with main's copy of the runner (the private repo's README has the command; $0, no model key), and
  comments one line on the PR: `Hidden tests: 10/10 passed on <head commit>`, or the names that failed, such as `check-03`.
- Never write what a check does, or its output, in a PR, Jira, Confluence or this repo. A session that builds Operon never opens
  the private repo. Nothing in GitHub enforces this; it is a rule.
- Run them again after every new commit. So turn a ready PR back to a draft before a fix is pushed, or the gate may merge the
  fix untested. The one exception is the same as in "Who does it" above: a clean merge of main that the gate made itself (`update-branch`).
  A merge of main that anyone else pushed needs a new run.
- A failed check goes back to the coder by name only. If main fails it too, or the coder says the check is wrong, the planning
  project looks at it; the PR stays a draft until then. No result (no access, setup trouble) is not a pass.
- They test the loop only, with a scripted screen and model. A pass says nothing about the browser or desktop executors, the API or
  the eval site, and replaces no other check.

**A wording-only fix after Fable passed (Vickey, 2026-12-26: yes to "once Fable has passed, a wording-only fix needs just the
Codex review").** This wins over every other place that asks for a new verifier or Fable run on a new head. Once the verifier
and Fable have both passed a head of the PR (a PASS that comes with notes counts, a list of problems without a PASS does not),
a later commit that only fixes wording needs a clean Codex review of the new head and nothing more from those two: their PASS stands.
- Wording-only means every line changed since the head they passed is prose in a Markdown file or a code comment, and it says the
  same thing better: a typo, grammar, a clearer sentence, a broken link or a wrong file name put right.
  In a file that tells agents what to do (anything in `.claude/`, any `CLAUDE.md` or `AGENTS.md`) only a typo, grammar, link or file name fix counts.
- Not wording-only: a change to what a rule requires, allows or forbids, or to when it applies; a number, date, price, model id,
  cap, command or setting; frontmatter; any text Operon sends to a model (everything under
  `src/operon/prompts/`, and task text in `evals/`); a comment a tool reads (such as `noqa`); any other line of code, a test, a workflow or a
  config file; a merge of main. When unsure, it is not wording-only. These get the verifier, Codex and Fable again, as below.
- Always compare with the last head both passed, not with the previous commit, so small fixes cannot add up to a real change unseen.
  The comment that asks for the Codex review (`@codex review`) names that head and asks Codex to say if anything since then is more than wording.
- If that Codex review finds a problem, a fix that is again wording-only follows this same rule once more. Any other fix gets the verifier, Codex and Fable
  again. If the next Codex review still finds problems, park the PR.
- Everything else still has to be true of the new head: required checks green, the "Real check:" link, every finding answered.
  Never post a new `operon-top-review` marker for a head Fable did not read. The comment before the hand merge links the
  two PASSes, names the head they were for, says "wording-only since then" and links GitHub's compare page from that head to the new one.

**Merging (Vickey, 2026-11-26: "Every PR can auto-merge but no paid runs without my explicit approval").** This is the
full rule; AGENTS.md and docs/CLAUDE-CODE-REFERENCE.md point here.
- A PR may merge once every automated check is green (`REQUIRED_CHECKS` in `scripts/pr_gate.py`: every job in `ci.yml`,
  `security.yml` and `red-test.yml` that runs on a PR; a test keeps the list complete. "Desktop (Linux container)", "Desktop (Windows runner)", "Browser end to end (Chromium)", "Live server tests" and "Scripted evals" run on every PR and are required (on a docs-only PR the desktop and browser ones pass without running their tests); "Nightly report" never runs on a PR; the two "Run room tasks" jobs and their report are not required until a follow-up PR, though a failed one still blocks), every Codex finding is answered (at most 3 Codex rounds, then park the PR, see below; the Codex review after a Fable fix commit does not count; see the pipeline skill), its description has a "Real check:" line whose link is a successful workflow run or job of the head commit, or a comment that embeds one (KAN-298), and Codex's review of the head has no unresolved findings, or, on a low-risk or risky PR, a clean backup review of that head against main when Codex has not completed a review of it (KAN-337). A needs-vickey PR no longer waits for Vickey (2026-12-21): its story thread merges it by hand after the verifier and Fable pass, see "Needs-vickey PRs merge without Vickey" below. The gate does not require the operon-verifier app's "Operon verifier" or "Operon top review" check runs: the PC that posts them cannot stay on, so an ordinary PR merges on green required checks and a clean Codex review (Vickey, 2026-12-18). A comment does not count as that review. A failed or still-running check of either name still blocks, like any other check.
- The PR gate (`.github/workflows/pr-gate.yml`, `scripts/pr_gate.py`, KAN-216/KAN-227) labels each PR `low-risk`,
  `risky` or `needs-vickey` (the PRs the gate never merges, which are merged by hand, after a verifier and a Fable review where "When the verifier and Fable run" above says: every workflow and action file except an edit to the four non-paid workflows, the paid-run machinery, the merge check, any `.claude/` file, the code owners file and the Terraform in `infra/`, see the Paid-run exception below), and merges ready `low-risk` and `risky` PRs itself when the repo variable `OPERON_AUTO_MERGE`
  is `on` (it is). It leaves out the `Vercel` commit status on a PR that changes no file under `dashboard/` and no Vercel config file, and counts it when it cannot see the whole file or status list (KAN-320). The gate does the merging; agents never merge by hand, except that a story thread may run
  `gh pr merge --squash --match-head-commit <sha>` only while no open `auto-work-paused` issue exists, the gate has posted its "would merge" note
  (`<!-- operon-gate-trial: <head sha> -->`) for that exact head, the PR is not labelled `needs-vickey`, Codex is clean on that head (or a clean backup review stands in), the PR description has a "Real check:" line whose link is a run or job of that head (or a comment embedding one), the branch does not conflict with main, and the thread
  has first run main's `scripts/pr_gate.py classify` on the PR's files itself and got `low-risk` or `risky` (a same-repo
  PR's own CI could post a fake note or remove labels, so the note and labels alone prove nothing). A fork PR is
  never merged by the gate. Never enable GitHub's own auto-merge (it is off repo-wide): it only waits for required
  checks and skips the Real check, Codex, and the other gate rules. A `needs-vickey` PR is merged by hand only with `gh pr merge --squash --match-head-commit <sha>` and only when: no open `auto-work-paused` issue exists, the verifier and Fable both passed that exact head (or an earlier one, under "A wording-only fix after Fable passed" above), Codex's review of that head is clean with every finding answered, the comment below is posted, every required check is green on that head, the description has a "Real check:" line whose link is a run or job of that head, and the branch does not conflict with main. The gate's would-merge note and a `low-risk` or `risky` classify result do not apply to it (KAN-336).
- **Code owner review (KAN-343).** `.github/CODEOWNERS` names Vickey for every needs-vickey path (a drift test keeps it in step with the gate), and once she turns on code owner review in main's ruleset GitHub blocks every merge of such a PR, by an agent, a bot or the gate, until she approves its head commit. She decided not to turn it on (2026-12-19, KAN-343: "its unnecessary"), and it has to stay off for the rule below to work. Agents never approve a PR and never use a bypass.
- While an open issue labelled `auto-work-paused` exists (Vickey wrote "pause"), the gate merges nothing and posts no would-merge or real-check notes, so no PR merges, and no agent merges by hand, even with an earlier would-merge note.
- **Ordinary PRs never wait for Vickey (Vickey, 2026-12-18: "ordinary should not come to me").** The gate merges a PR that main's `scripts/pr_gate.py classify`
  labels `low-risk` or `risky` itself, without asking her, once CI is clean (every required check green on the head) and
  Codex is clean on the head with every finding answered (her words: "ordinary PRs can merge once CI and Codex are
  clean"), the "Real check:" and "Who did what" lines are filled, mergeable_state is clean and no `auto-work-paused` issue is open.
  The PC verifier does not have to be on. Nothing here allows a paid run.
- **Needs-vickey PRs merge without Vickey (Vickey, 2026-12-21: "needs-vickey can be merged too without me").** Only her
  "merge" step is gone; every check and review stays. The gate still never merges these, so the story thread merges the
  PR by hand under the conditions above. Right before that it must post a one-line comment on the PR that quotes Vickey's standing OK ("needs-vickey can be merged too without me", 2026-12-21) and links the verifier PASS, the Fable PASS and the green run for that head (KAN-336; the two PASS links only where those reviews run).
  This replaces her per-PR "merge" everywhere it is still written.
  Merging starts no paid run: every paid job still waits for her Approve in `paid-runs`. One kind of PR still
  waits for her own "merge", because it is about paid runs: one that removes or weakens that Approve step or the no-paid-run
  rule, or raises a cost cap. The verifier and Fable each say in their verdict whether the PR does that.
- Fable reviews only needs-vickey PRs (Vickey, 2026-12-06) that touch paid runs, costs or the merge check (above), and so does the verifier, which can be any model (Vickey, 2026-12-08). needs-vickey PRs are still never merged by the gate. The story-thread verifier and Fable are the review before the story thread merges those. The auto-merge gate for a low-risk or risky PR does not require the operon-verifier app's check runs. A plain risky PR merges on Codex's clean review of the head, or on a clean backup review of that head against main when Codex has not completed a review of it (KAN-337). A comment does not count as that review. The needs-vickey review is in a fresh session that is
  not the coordinator and did not write or verify the change, so someone checks on Vickey's behalf. Post its verdict on
  the PR verbatim, with the marker, in its own comment. That Fable verdict comment is what the hand merge relies on; the auto-merge gate does not trust it. Fix what it finds; once it passes on the head, post
  `<!-- operon-top-review: PASS <full head sha> -->` in that comment. Run the review once, at the end, on the final commit, not after every fix (Vickey,
  2026-11-30). If fixing its notes needs a new commit that is not wording-only ("A wording-only fix after Fable passed" above), re-run the verifier, a Codex review (the gate needs one on the
  head) and one more review on the new head. If that second review or its Codex review still finds problems, park
  the PR instead of starting another round. Any other new commit also needs a new review, unless it is wording-only.
- **Park a PR, don't ping (Vickey, 2026-12-21: "Only bug me for paid runs").** When a review limit is reached with findings left, post one
  comment on the PR listing them, turn it back to a draft, leave the Jira story In Review, and go on with other work. The draft PR and the In Review story are the record, and the 6 PM review lists each parked PR every day, right after the stuck items, until it is picked up again, merged or closed (Vickey, 2026-12-30): the story, the PR link, what is left, how many days it has been parked and what to do next.
  The project chat may give a parked PR another review round without asking Vickey, and decides when to merge, never
  skipping a check (her spoken yes, 2026-12-27). A PR that weakens the paid-run safeguards or raises a cost cap still waits
  for her "merge".
- **Paid-run exception (label `needs-vickey`).** Only a PR that could start or change a paid run, change the merge
  check, or change a Claude Code config file waits for Vickey, and so does a change to the cloud infrastructure paid
  runs use (`infra/`) (Vickey, 2026-11-26; shrunk 2026-11-30, "Yes": script and eval changes that cannot start
  or fund a paid run still auto-merge, and the verifier and Fable review only needs-vickey PRs, so they do not wait for either review). Since 2026-12-21 "waits for Vickey" in this list means: the gate does not merge it, and it needs the hand merge described above (with the verifier and Fable where they apply), not her "merge".
  - Waits for Vickey (`needs-vickey`): `.github/workflows/**` and `.github/actions/**` (a rename into or out of them
    too), every one, whatever its text (a text check of workflow YAML kept missing tricks, so none is approved by
    scanning it), except an edit to the four non-paid workflows (`ci.yml`, `security.yml`, `red-test.yml`,
    `dashboard-data.yml`, `WORKFLOWS_FREE` in `scripts/pr_gate.py`), which is risky (Vickey,
    2026-12-02: they run no paid job, and every paid job waits for her Approve in the `paid-runs` environment; adding,
    removing or renaming one still waits); every file in a `.claude/` folder at any depth (plain agent definitions and skill files too: `.github/CODEOWNERS` owns the whole folder, KAN-343), and any `.mcp.json`; the merge check (`scripts/pr_gate.py`, `scripts/gate_common.py`, `scripts/post_review_check.py`, `tests/ci/test_pr_gate.py`, `docs/verifier-app.md`); the code owners file (`.github/CODEOWNERS`, and `CODEOWNERS` or `docs/CODEOWNERS` if one is added, KAN-343); the test files a paid job imports with a model key in its environment (`tests/__init__.py`, `tests/browser_e2e/__init__.py`, `tests/browser_e2e/site.py`, `tests/browser_e2e/task_pages.py`, `tests/run_room_report.py`, KAN-603); `evals/**` except
    JSON recordings under `evals/recordings/`, an edit to a free module (`EVALS_FREE` in `scripts/pr_gate.py`: the
    offline `evals/harness.py`, `scenarios.py`, `scripted_recordings.py`, `__main__.py`, and the old own-suite runners
    no paid workflow runs, `live_hybrid_bench.py`, `live_smoke.py`, `live_view_check.py`; `live_desktop_bench.py`
    waits, a runner script runs it by hand; running one with a real key still needs Vickey's OK) and an edit to a
    report helper (`evals/replay.py`, `evals/failure_cause.py`; paid eval modules import them but they set no cost or
    model); the free ones are `risky`;
    any other eval module (`evals/__init__.py`, the task files, `live_bench.py`, OSWorld, grounding) and every added
    eval file waits; `scripts/**` except an edit to `scripts/red_test_check.py` (`risky`); a Markdown file (`.md`) under
    `evals/`, `infra/` or `scripts/` is `risky` whatever the change (it cannot run; for a rename both names must be
    Markdown, and not in a dot folder such as a nested `.claude/`); cost caps, model prices, ids, defaults and settings
    (`src/operon/models/usage.py`, `src/operon/models/catalog.py`, `src/operon/core/settings.py`,
    `src/operon/agent/backends/model_adapter/registry.py`, `src/operon/agent/backends/model_adapter/models.yaml`,
    `src/operon/api/runtime_config.py`, `src/operon/api/runtime/services.py`, `src/operon/clients/**`,
    `src/operon/agent/backends/model_adapter/transports/**`, `src/operon/api/run_usage.py`, the run cost totals; `observer.py` is `risky`, as it only shows the totals
    `run_usage.py` computes and cannot change them, and so is `run_outcome.py`, the done label it shows); cloud infrastructure
    (`infra/**`, the Terraform and VM startup script: merging creates nothing, but it sets what the paid machines cost
    and may reach, KAN-279); a package with the same name as any listed `.py` file (`usage/` next to `usage.py`); any
    PR with 3000 or more changed files (the file list may be cut short).
  - No `.claude/` file is read or judged by its text: every one is `needs-vickey` since KAN-343, because CODEOWNERS owns the
    folder and the gate stays in step with it.
  - Risky, not Vickey: other GitHub settings files (`dependabot.yml`, issue and PR
    templates), the rules files (`CLAUDE.md`, `AGENTS.md`, `docs/CLAUDE-CODE-REFERENCE.md`, `docs/merging.md`, `docs/commands.md`, `docs/benchmarks-reference.md`, `docs/lessons/`, any `CLAUDE.md` or
    `AGENTS.md` in a subfolder), and the free
    evals and script edits above.
  - When unsure, or when a file cannot be read, it is `needs-vickey`. A `low-risk` label never overrides this.
- **No paid run without Vickey's explicit OK for that run and its cost:** no `/bench` comment, no manual start of
  `benchmark.yml`, `grounding.yml`, `osworld-bench.yml`, `osworld-v2-bench.yml`, `waa-bench.yml`, `osworld-full-bench.yml`, `mind2web.yml`, `webarena.yml`, `webgames.yml`, `vpi-bench.yml`, `sanity.yml` or `run-room-live.yml`, no local run with a real model key, and no PR whose own CI
  would use a model key. Approval is per PR and per run: an earlier "merge", a "yes" to another question, a green check,
  a clean Codex review or a reviewer PASS do not count. Every paid job runs in the `paid-runs` environment and waits for
  Vickey's Approve in GitHub (KAN-282); an agent never approves a waiting `paid-runs` run (no pending_deployments call, no
  bypass), even with her OK for the run. Until agents move to their own account (KAN-343) they act as Vickey's account, so the Approve button is a hard stop against a
  run starting by accident and a notification to her, but an agent's token could still approve through the API; the
  no-approve rule is what stops that. After the move only Vickey is a required reviewer of `paid-runs`, so an agent cannot approve. An agent never changes the `paid-runs` environment (reviewers, branch rule, bypass,
  secrets) and never adds a model key as a repo secret.
- Marker comments come from the same account that opens PRs, so they are only as trustworthy as the review behind them.
  Gate merges use `GITHUB_TOKEN` and start no push CI, so the `start-main-ci` job starts `ci.yml` on `main` after a sweep that merged, unless a full run already covers that commit (KAN-283). The gate deletes the branch of a same-repo PR it merged, except `main`, a branch another open PR uses as head or base, or one that moved after the merge (KAN-381).

