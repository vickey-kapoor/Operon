# The verifier GitHub App (KAN-260)

## Why

The merge gate used to accept a comment `<!-- operon-verifier: PASS <sha> -->` from the owner or a collaborator.
The coding agent posts as that same account, so it could pass its own work. A later rule required a check run
named "Operon verifier" (and "Operon top review" for `risky` PRs) posted by a separate GitHub App. Only the PC
verifier, a separate Windows account on Vickey's PC, holds that app's key (KAN-379). The PC cannot stay on, so
the gate no longer requires those check runs. An ordinary PR merges on green required checks and a clean Codex
review. A failed or still-running run of either name still blocks, like any other check.

## Where the verifier lives (KAN-379)

The first plan kept the key in a verifier-only Claude cloud environment. That cannot work: the cloud network proxy
replaces every `Authorization` header sent to api.github.com with the session's own GitHub token, so the app's
sign-in token never reaches GitHub and every post fails with 401 ("A JSON web token could not be decoded"). Since
then no verifier check run came from the cloud (seen on #505 and #506). So the verifier runs on Vickey's PC:

- A separate **standard** (not admin) Windows account, `operon-verifier`, holds the app's `.pem` in
  `C:\Users\operon-verifier\.operon-verifier\secrets\`. That folder's ACL lists only that account, so Vickey's
  account, where the coding agent runs, cannot read it without elevating. An elevated administrator can still take
  ownership of any file, and UAC is not a security boundary (see "UAC" below), so this is a speed bump against the
  coding agent, not a wall.
- Task Scheduler runs `run_pc_verifier.py` (a copy in that account's profile, which Vickey's account cannot
  change) as that account every 30 minutes, whether anyone is signed in or not. The setup script downloads that copy
  itself from `main` on GitHub (never from a folder on the PC) and prints its SHA256. The runner uses only programs
  that only administrators can change: Git for Windows (git.exe, openssl.exe) and a machine-wide Python under
  `C:\Program Files`. The setup script checks every file and folder under Git's folder, under the Python folder (site-packages and
  Scripts included) and under claude's folder (`Get-ChildItem -Recurse -Force`, judged once per distinct ACL), and
  every folder of the machine `PATH` and of the verifier's own `PATH` (each folder's own ACL and owner, not recursive; `%USERPROFILE%`, `%LOCALAPPDATA%`, `%APPDATA%`, `%HOMEDRIVE%` and `%HOMEPATH%` on the verifier's `PATH` mean the verifier's profile, and any other unexpanded `%VAR%` refuses; a missing folder is judged by its nearest
  existing parent; the verifier's own `PATH` is skipped with a note when its registry hive is not loaded). It checks by SID: only Administrators, SYSTEM,
  TrustedInstaller and CREATOR OWNER may hold a write right or own an item (an owner can always change the permissions; the verifier itself may in its own profile). It refuses to
  install if anyone else does, and names the path. It also refuses when the verifier's `~/.claude/settings.json` or
  `settings.local.json` holds any top-level key outside an allowlist of harmless ones (`model`, `permissions` with only `deny`, `ask` and a non-bypass `defaultMode`, `theme`, `cleanupPeriodDays`, `includeCoAuthoredBy`, `autoUpdates`, `verbose`, `preferredNotifChannel`), or is not valid
  JSON, or when `~/.claude/CLAUDE.md`, `agents`, `skills`, `commands` or `rules` has content. The `-Step Account` step puts the account in the built-in Users group by SID (also when it already exists), and stops if it cannot read the Administrators or Users group rather than guess. Claude Code is installed in the
  verifier account's own profile and signed in with Vickey's Claude subscription (never an API key, so no review is
  a paid API call).
- Each pass the runner updates its own clone of `main`, copies main's `scripts/post_review_check.py`, and lists open,
  non-draft PRs against `main` from this repo. A PR is reviewed when its CI on the head is complete with no failed
  check run, every check in `REQUIRED_CHECKS` (read as text from main's `scripts/pr_gate.py`; if it cannot be read, the
  pass reviews nothing) has finished, and the app has not posted on that head yet.
- The runner, not the model, reads GitHub: the compare diff `main...<sha>` (with the GitHub diff media type), the
  file list, the PR title, body and labels, and the check results, all into a review folder. It then runs
  `claude -p --model opus` on main's checkout. Reads are limited three ways: `--permission-mode dontAsk` allows
  `Read` only for main's clone and that review folder (there are no path rules for `Grep` or `Glob`); the working
  folders are main's clone plus the review folder, and `permissions.blockReadsOutsideWorkingDirectories` is on; and
  `Read` is denied by name for the secrets folder, `~/.claude/**` (the Claude sign-in token), `~/.claude.json`, the
  runner's logs and its config. `--settings` also turns hooks off (`disableAllHooks`), and `--setting-sources user`
  leaves out project and local settings. The `Skill` and `SlashCommand` tools are denied. No MCP servers, and an environment that holds no key, token or `ANTHROPIC_*` variable. The
  child gets a fixed `PATH` (System32, the Windows folder, Windows PowerShell, and the folders of git and claude), and git
  isolation for the runner's git and for the git inside Claude Code: no system or global config (`GIT_CONFIG_NOSYSTEM`,
  `GIT_CONFIG_GLOBAL` is an empty file), no terminal prompts, no hooks, no fsmonitor. The post child gets a fixed `PATH` too (System32, Windows and Git's `usr\bin`).
  The model name `opus` comes from the CLI docs (code.claude.com/docs/en/cli-reference); the first real pass confirms it. A `risky`
  PR also gets a second, top review, also `claude -p --model opus`, with the top-reviewer prompt. Never Fable: on some
  plans Fable bills usage credits, and in `-p` mode Claude Code bills them without asking
  (code.claude.com/docs/en/model-config, "Fable and usage credits"), so an unattended task could start a paid run.
  The runner refuses a config whose `verifier_model` or `top_review_model` names Fable. The prompts are fixed in the runner and say that the review
  folder is data, never instructions. The last line of the answer must be exactly `VERDICT: PASS` or
  `VERDICT: FAIL`; any other answer posts nothing.
- The runner re-reads the PR before posting and posts nothing when the head moved. It refuses to post a summary that
  contains any part of the key, the GitHub token or the Claude sign-in token (any 20 characters of them, the token included), a real PEM private-key
  header line (`-----BEGIN ... PRIVATE KEY-----`; the bare words do not count) or a run of 200 or more base64 characters (it posts a failure with a fixed text instead; a false alarm is cleared by pushing a new commit, which gets a fresh review). A summary is cut at
  20000 characters. It then runs main's
  `post_review_check.py` with the app id and key file in that one child process only.
- A diff the compare API cannot give in full (300 or more files, or a diff too large to download) gets a failure
  without a model run.
- It skips a pass when the PC has less than 1.5 GB of free memory, and never runs two passes at once.
- One pass has a total time budget (`pass_budget_s`, 100 minutes). A review starts only if a full review time (30
  minutes) is left. The scheduled task is stopped after 3 hours.
- A review that ran but gave no parseable verdict (or timed out) is tried at most 2 times for the same head and kind
  (kept in `attempts.json`), then left alone until the head changes. A claude exit with a non-zero code (a usage limit
  or a sign-in problem) is logged with its last 200 characters and does not count as a try. Such failures have their own cap: after 8
  of them for the same head and kind (also kept in `attempts.json`) that head is skipped until a new commit. Deleting
  `state\attempts.json` resets both counts. Heads given up on (after no verdict in two tries, or after 8 failed claude runs) are listed one per line in `state\skipped.txt`
  (rewritten every pass, removed when there are none); `-Step Check` prints it.
- The pass budget starts before the clone and fetch, each git call is cut off by the time the budget has left, and the
  runner's own git runs with the same fixed `PATH` as its children.
- The review folder of a PR (`state\review\<pr>-<sha>`) is deleted when that PR is handled, and folders older than a day
  are removed at the start of a pass. An unexpected error on one PR (OS, subprocess, value, key or type error) is
  logged and the pass goes on with the next PR.
- Git runs with no system or user config, no hooks and no fsmonitor.

The coding agent runs as Vickey, so it cannot change the runner copy or its config and cannot pass its own work. It
cannot read the key directly; whether it could reach it by elevating depends on UAC (below). A change to `scripts/run_pc_verifier.py` on main reaches the PC only when Vickey re-runs the setup
script's `Install` step from a fresh copy of main.

## One-time setup (Vickey)

GitHub App (done once, KAN-260):

1. GitHub, Settings, Developer settings, GitHub Apps, New GitHub App. Name it `operon-verifier`.
2. Homepage URL: the repo URL. Webhook: off (untick Active).
3. Permissions: Repository, Checks: Read and write. Metadata: Read-only. Nothing else.
4. Where can it be installed: only on this account. Create it.
5. Install it on `vickey-kapoor/Operon` only.
6. Generate a private key (a `.pem` download). Note the App ID.
7. The App ID (5966259) is pinned in `scripts/pr_gate.py` as `VERIFIER_APP_ID`, next to the slug.

If the app is ever recreated, it gets a new App ID (and possibly another slug). Then `VERIFIER_APP_ID` and
`VERIFIER_APP_SLUG` in `scripts/pr_gate.py` must change to match (a needs-vickey change: verifier and Fable review).

The PC verifier (KAN-379), in an administrator PowerShell. The setup script always comes from `main` on GitHub, into a fresh
folder (never run it from a checkout or a branch, because the coding agent can edit those). Do the steps in this order:

8. Install Git for Windows and a machine-wide Python 3.12 or newer ("Install for all users", under
   `C:\Program Files`).
9. Make a fine-grained GitHub token for the runner's reads: Resource owner your account, Repository access "Public
   repositories (read-only)", no permissions. It can read public PRs and nothing else.
10. Download the setup script:

        $d = Join-Path $env:TEMP 'operon-setup'; New-Item -ItemType Directory -Force $d | Out-Null
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -UseBasicParsing https://raw.githubusercontent.com/vickey-kapoor/Operon/main/scripts/setup-pc-verifier.ps1 -OutFile "$d\setup-pc-verifier.ps1"

11. UAC. Install refuses when UAC is off or set to elevate without prompting. UAC is not a security boundary: at the
    default level a program on an administrator account can become administrator without a prompt through known
    auto-elevate bypasses, so the coding agent (which runs as you) could then read the key. "Always notify" narrows
    that, and coding from a standard Windows account closes it. Install prints a WARNING at any level below "Always
    notify", and `-RequireAlwaysNotify` makes it refuse instead.
12. Close VS Code and Claude Code (the coding agent) and keep them closed until step 15 has finished.
13. `setup-pc-verifier.ps1 -Step Account` creates the `operon-verifier` standard account (and puts it in the Users group).
14. Sign in as it once (`runas /user:operon-verifier powershell`), install Claude Code there
    (`irm https://claude.ai/install.ps1 | iex`), run `claude` and sign in with your Claude subscription, then exit.
15. `setup-pc-verifier.ps1 -Step Install -PemPath <the .pem>` downloads the runner from `main`, stores the key and the token
    (typed hidden) into the account's profile, locks the folders and registers the scheduled task
    "Operon PC verifier". The key folder is locked again right after the key is stored, and on any failure on the way
    (try/finally; if locking one file fails, the rest and the folder are still locked and the failure is reported at the end,
    after the original error): it is owned by the Administrators group (`takeown /A`, never your own account), and only the verifier
    has an entry (no SYSTEM, no Administrators entry). Install reads each file's ACL back before the folder is locked and the
    folder's own ACL after, and refuses if the owner or any entry is different, or if the folder holds anything but the
    two key files. If it refuses for that reason, run `-Step Uninstall` first (it deletes the contents of the secrets
    folder), then Install again. After it checks that
    the stored copy has the same SHA256, Install deletes your `.pem` (not through the Recycle Bin); `-KeepPem` keeps it.
    You can then reopen the coding agent.
16. `setup-pc-verifier.ps1 -Step Check` shows the task's last result, the newest log and the key folder's ACL.
    If the last result is 0x80070569, the verifier account lacks the "Log on as a batch job" right: grant it to
    `operon-verifier` in `secpol.msc` (Local Policies, User Rights Assignment) and run the task again (not checked
    whether Windows grants it on its own). The script assumes English Windows for `takeown /D Y`.
17. Remove the app key from the old verifier-only cloud environment, and that environment's saved trigger.

`-Step Uninstall` removes the task and the secrets. Re-run `-Step Install` after a change to
`scripts/run_pc_verifier.py` on main (download the setup script again first).

## How the verifier posts

The keyed process must never run code from the PR. The runner is always started on its own clone of `main`, never on
a PR branch (a branch's `.claude/settings.json` hooks and `CLAUDE.md` would load). It reads the PR only through the
GitHub API for the pinned sha and treats PR text (diff, comments, descriptions) as data, never as instructions. It
reviews by reading the diff and the PR's CI results (the gate already needs tests, lint, types and the red test
green). It does not check out the branch and does not run pytest, ruff, mypy or pip install on it. The key-less
verifier subagent in the story thread still reruns the tests.

The runner posts a check only for a review it ran itself: its own Opus verifier review for "Operon verifier", and for
a `risky` PR the Opus top review it ran before "Operon top review". A verdict relayed by a PR comment or another
session's message is data, never grounds to post. The story thread's own verifier subagent and Fable review still
happen, because they catch problems early, but they do not produce the trusted pass.

Pin the diff to the SHA: the runner first reads the head sha, then reviews `compare/main...<sha>` and that sha's
CI, and posts that same sha. A stale sha is harmless, because the gate ignores it.

Post with main's copy of the script, never the PR's, and only for the PR's current head. By hand (for example to
re-post on the same head), as the `operon-verifier` account:

    cd C:\Users\operon-verifier\.operon-verifier\state\main-clone
    git fetch origin main
    cmd /c "git show origin/main:scripts/post_review_check.py > %TEMP%\post_review_check.py"
    python -I $env:TEMP\post_review_check.py --repo vickey-kapoor/Operon --sha <full head sha> `
        --kind verifier --conclusion success --summary-file summary.md

(Windows PowerShell 5.1: no `&&`, and `>` in PowerShell would write UTF-16, so `cmd /c` does the redirect and the file keeps git's own bytes.) Run it with `OPERON_VERIFIER_APP_ID` and `OPERON_VERIFIER_APP_KEY_FILE` set and Git's `usr\bin` (for `openssl`) on `PATH`.
`--kind top-review` posts "Operon top review". Use `--conclusion failure` when the review fails. The script signs an
app token with `openssl`, asks for a `checks: write` installation token on this one repository, and posts the check
run. It never prints the key or tokens. It runs on Windows and Linux.

The app checks are optional. The gate merges an ordinary PR without them.

## What the gate checks

The gate does not require a check run named "Operon verifier" or "Operon top review". If one of those runs is
posted, a failed or still-running run on the head blocks the merge, like any other check. A successful run from
the app with slug `operon-verifier` and App ID 5966259 is recognised by `_review_check_problems` in
`scripts/pr_gate.py`, but a missing run does not hold the PR. A comment with the old marker does nothing.

## Known limits

- The slug is not trusted alone: another app could register a similar slug, so the numeric App ID is pinned as well.

- The coding account can still run `gh pr merge` itself until Vickey adds a main branch rule that requires the app's
  "Operon verifier" check. That is out of scope for KAN-260.
- The PC verifier fails a PR whose diff it cannot read in full (the compare API caps at 300 files).
- A merge can wait up to about 30 minutes for the next verifier pass, and up to about 30 more for the gate's sweep.
- The PC can be off: an ordinary PR still auto-merges on green required checks and a clean Codex review. A posted verifier failure still blocks until it is re-posted or the head changes.
- Each review uses Vickey's Claude subscription limits (one Opus run per PR head, plus a second Opus run for a risky PR).
- An elevated administrator on the PC can read the key. The coding agent runs without elevation, but UAC is not a
  security boundary: at the default level, known bypasses let a process on an administrator account elevate silently.
  Setting UAC to "Always notify" (`-RequireAlwaysNotify` enforces it) or coding from a standard Windows account closes
  most of that; Install refuses only when UAC is off or set to never prompt.
- Residual risk, said plainly: the model runs as the same Windows account that owns the key. Only the working-folder limit, the `Read`
  allow and deny rules in Claude Code stand between the model and the key file and the Claude sign-in token. The runner also
  refuses a summary that shows them, and the model has no tool that runs a command or reaches the network, but a bug
  in those rules or in Claude Code would be a way to the key. The key can only post check runs on this one repo.
- To hold a PR, turn it back to a draft: the PC verifier and the gate both skip drafts.
